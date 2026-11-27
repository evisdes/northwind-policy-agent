"""Long-term user memory for the policy agent, stored in Pinecone (namespace "memory").

Why Pinecone: Render's free plan wipes local files on every restart, so a JSON or SQLite
file would not survive. The Pinecone index is already configured and durable.

Five questions:
  What we keep    - stable, high-confidence facts about the user (role, base office,
                    how they travel, preferences). Never one-off trip details, tool output,
                    document text, or secrets.
  When we write   - after each agent turn, a write gate reads ONLY the user's own message,
                    proposes candidate facts, and keeps those that pass the rules below.
  Where it lives  - Pinecone, same index as the documents, separate namespace "memory".
                    One record per fact: id "<user_id>:<hash>", embedding of the fact,
                    metadata with provenance and timestamps.
  How we retrieve - before each agent turn, the user's memories most similar to the
                    question are recalled (filtered by user_id) and given to the agent.
  When we forget  - the user clicks Forget (one fact or all), a new fact replaces a
                    near-duplicate, or a fact is unused for MEMORY_TTL_DAYS (decay).
"""

import hashlib
import json
import os
import re
import time

from openai import OpenAI

import rag

NAMESPACE = "memory"
GATE_MODEL = "gpt-4o-mini"
MIN_CONFIDENCE = 0.8
MEMORY_TTL_DAYS = int(os.getenv("MEMORY_TTL_DAYS", "90"))
DUPLICATE_SCORE = 0.9  # a new fact this similar to an existing one replaces it
RECALL_TOP_K = 5
ALLOWED_CATEGORIES = {"role", "location", "travel", "preference", "team"}
SINGLE_VALUE = {"role", "location"}  # a new one replaces the old one

# Things that must never be stored, whatever the model says.
SECRET_PATTERN = re.compile(
    r"(sk-[A-Za-z0-9_-]{10,}|pcsk_[A-Za-z0-9_]{10,}|password|passcode|api[ _-]?key|token|"
    r"\b\d{6,}\b|iban|credit card|@[a-z0-9-]+\.[a-z]{2,})",
    re.IGNORECASE,
)

GATE_PROMPT = """You decide what to remember about a user of a company-policy assistant.

Read ONLY the user's message below. Propose facts about the USER THEMSELF that will still be
true and useful in future, unrelated conversations: their role, team, base office or city,
how they usually travel, lasting preferences for answers.

Do NOT propose:
- one-off details of a single trip or request (dates, distances, this week's hotel price)
- questions, policy facts, numbers from documents, or anything the user is asking about
- anything about other people, or secrets (passwords, keys, account numbers)

For each candidate give:
  fact: a short third-person sentence, e.g. "Is a field engineer."
  category: one of role, location, travel, preference, team, other
  stable: true if it will likely still be true in months, else false
  explicit: true ONLY if the user directly stated it as generally true ("I am...", "I work in...",
            "I always/usually...", "please always..."). false if you are inferring it from a
            single event (e.g. "drove to Sheffield on Tuesday" does NOT mean "usually drives").
  confidence: 0.0-1.0, how sure you are the user really stated it about themselves

Reply with JSON only: {{"candidates": [{{"fact": ..., "category": ..., "stable": ..., "explicit": ..., "confidence": ...}}]}}
Return {{"candidates": []}} if there is nothing worth remembering.

User's message:
\"\"\"{message}\"\"\""""

_client = OpenAI()


def clean_user_id(user_id: str) -> str:
    """Lowercase slug, so IDs are safe Pinecone ID prefixes ("Alex D." -> "alex-d")."""
    return re.sub(r"[^a-z0-9]+", "-", user_id.lower()).strip("-")[:40]


def _index():
    return rag._get_index()


def _now() -> int:
    return int(time.time())


def _fact_id(user_id: str, fact: str) -> str:
    return f"{user_id}:{hashlib.sha1(fact.lower().strip().encode()).hexdigest()[:12]}"


# --- Write gate -------------------------------------------------------------------------
def write_gate(user_id: str, user_message: str) -> dict:
    """Propose facts from the user's own message and persist only those that pass the gate.

    Returns {"saved": [...], "rejected": [{"fact", "reason"}], "tokens": int}.
    Provenance: only text the user typed is ever a source. Tool results and documents never
    reach this function, and a message that looks like prompt injection is refused whole.
    """
    result = {"saved": [], "rejected": [], "tokens": 0}
    if rag.is_suspicious(user_message):
        result["rejected"].append(
            {"fact": user_message[:120], "reason": "untrusted: message tries to instruct the AI"}
        )
        return result

    resp = _client.chat.completions.create(
        model=GATE_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": GATE_PROMPT.format(message=user_message[:2000])}],
    )
    result["tokens"] = resp.usage.total_tokens if resp.usage else 0
    try:
        candidates = json.loads(resp.choices[0].message.content).get("candidates", [])
    except (json.JSONDecodeError, AttributeError):
        candidates = []

    for c in candidates[:5]:
        fact = str(c.get("fact", "")).strip()
        category = str(c.get("category", "other")).lower()
        confidence = float(c.get("confidence", 0) or 0)
        # The rules live in code, not just in the prompt.
        if not fact:
            continue
        if SECRET_PATTERN.search(fact):
            reason = "looks like a secret or personal identifier"
        elif not c.get("stable"):
            reason = "not stable (one-off detail)"
        elif not c.get("explicit"):
            reason = "inferred, not stated by the user"
        elif confidence < MIN_CONFIDENCE:
            reason = f"low confidence ({confidence:.2f} < {MIN_CONFIDENCE})"
        elif category not in ALLOWED_CATEGORIES:
            reason = f"category '{category}' is not kept"
        elif len(fact) > 200:
            reason = "too long to be a single fact"
        else:
            reason = ""
        if reason:
            result["rejected"].append({"fact": fact, "reason": reason})
            continue
        result["saved"].append(_save(user_id, fact, category, confidence, user_message))
    return result


def _save(user_id: str, fact: str, category: str, confidence: float, source_text: str) -> dict:
    [vector], _ = rag.embed(_client, [fact])
    index = _index()
    replaced = None
    if category in SINGLE_VALUE:
        # One role and one base location at a time: the newest statement wins.
        old = [m for m in list_memories(user_id) if m.get("category") == category]
        if old:
            replaced = ", ".join(m["fact"] for m in old)
            index.delete(ids=[m["id"] for m in old], namespace=NAMESPACE)
    else:
        # Replace a near-duplicate in the same category instead of storing it twice.
        hits = index.query(
            vector=vector, top_k=1, include_metadata=True, namespace=NAMESPACE,
            filter={"user_id": user_id, "category": category},
        ).matches
        if hits and hits[0].score >= DUPLICATE_SCORE:
            replaced = hits[0].metadata.get("fact")
            index.delete(ids=[hits[0].id], namespace=NAMESPACE)
    now = _now()
    record = {
        "user_id": user_id,
        "fact": fact,
        "category": category,
        "confidence": round(confidence, 2),
        "source": "user_message",  # provenance: only ever the user's own words
        "source_excerpt": source_text[:200],
        "created_at": now,
        "last_used_at": now,
    }
    index.upsert(vectors=[{"id": _fact_id(user_id, fact), "values": vector, "metadata": record}],
                 namespace=NAMESPACE)
    return {"id": _fact_id(user_id, fact), "fact": fact, "category": category,
            "confidence": round(confidence, 2), "replaced": replaced}


# --- Retrieve ---------------------------------------------------------------------------
def recall(user_id: str, question: str, top_k: int = RECALL_TOP_K) -> list[dict]:
    """The user's memories most relevant to the question. Expired ones are forgotten first."""
    decay(user_id)
    [vector], _ = rag.embed(_client, [question])
    matches = _index().query(
        vector=vector, top_k=top_k, include_metadata=True, namespace=NAMESPACE,
        filter={"user_id": user_id},
    ).matches
    found = [
        {"id": m.id, "fact": m.metadata["fact"], "category": m.metadata.get("category", ""),
         "score": round(float(m.score), 3)}
        for m in matches if m.metadata and "fact" in m.metadata
    ]
    now = _now()
    for m in found:  # touch: recalled memories stay alive
        _index().update(id=m["id"], set_metadata={"last_used_at": now}, namespace=NAMESPACE)
    return found


def list_memories(user_id: str) -> list[dict]:
    """Everything stored for a user, newest first."""
    index = _index()
    ids = []
    for page in index.list(prefix=f"{user_id}:", namespace=NAMESPACE):
        ids += page if isinstance(page, list) else [v.id for v in page.vectors]
    if not ids:
        return []
    fetched = index.fetch(ids=ids, namespace=NAMESPACE).vectors
    out = [{"id": vid, **{k: v.metadata.get(k) for k in
            ("fact", "category", "confidence", "source", "source_excerpt", "created_at", "last_used_at")}}
           for vid, v in fetched.items()]
    return sorted(out, key=lambda m: m.get("created_at") or 0, reverse=True)


# --- Forget -----------------------------------------------------------------------------
def forget(user_id: str, memory_id: str | None = None) -> int:
    """Delete one memory, or all of a user's memories. Returns how many were deleted."""
    if memory_id:
        if not memory_id.startswith(f"{user_id}:"):
            return 0
        _index().delete(ids=[memory_id], namespace=NAMESPACE)
        return 1
    ids = [m["id"] for m in list_memories(user_id)]
    if ids:
        _index().delete(ids=ids, namespace=NAMESPACE)
    return len(ids)


def decay(user_id: str) -> int:
    """Forget memories not used for MEMORY_TTL_DAYS. Returns how many were removed."""
    cutoff = _now() - MEMORY_TTL_DAYS * 86400
    stale = [m["id"] for m in list_memories(user_id) if (m.get("last_used_at") or 0) < cutoff]
    if stale:
        _index().delete(ids=stale, namespace=NAMESPACE)
    return len(stale)
