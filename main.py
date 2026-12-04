import os
import re
import secrets

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Query
from openai import OpenAI, OpenAIError
from pydantic import BaseModel, Field

# Load settings (OPENAI_API_KEY, PINECONE_*, INGEST_TOKEN) from the .env file locally.
# On Render they come from the service's environment variables instead.
load_dotenv()

import rag  # noqa: E402  (imported after load_dotenv so it sees the settings)

# gpt-4o-mini: cheap, fast, good enough for short Q&A.
MODEL = "gpt-4o-mini"
# USD per 1M tokens (OpenAI list price for gpt-4o-mini)
PRICE_INPUT_PER_M = 0.15
PRICE_OUTPUT_PER_M = 0.60

# Wallet safety: cap how much a single call can cost.
MAX_QUESTION_CHARS = 2000
MAX_OUTPUT_TOKENS = 500
MAX_INGEST_CHARS = 50_000  # ~12k tokens, about $0.0003 to embed

# --- RAG grounding -----------------------------------------------------------
ASK_TOP_K = int(os.getenv("ASK_TOP_K", "5"))  # chunks retrieved per question

# Exact sentence the model must use when the context can't answer the question.
REFUSAL = "I don't have enough information to answer that."

# Course grounding template. Sent as the user message; {retrieved_chunks} and {question} are filled in.
GROUNDING_PROMPT = """Answer using ONLY the context below.
If the context does not contain the answer, say:
"I don't have enough information to answer that."
Cite the document_id of each chunk you used.

Context:
{retrieved_chunks}

Question: {question}"""

# How each retrieved chunk appears inside {retrieved_chunks}, so the model can see its document_id.
CHUNK_TEMPLATE = "[document_id: {document_id} | chunk: {chunk_index} | source: {source}]\n{text}"
# -----------------------------------------------------------------------------

app = FastAPI(title="Bootcamp /ask API")
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=MAX_QUESTION_CHARS)
    # Demo switch: simulate a bad model output so the guardrail can be shown catching it.
    force_bad: bool = False
    # Metadata filter: only search these documents (empty = search everything).
    document_ids: list[str] = Field(default_factory=list, max_length=20)


class Source(BaseModel):
    source: str
    document_id: str = ""
    chunk_index: int = 0
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    model: str
    tokens_used: int
    cost_usd: float
    retrieved_chunk_ids: list[str] = []  # "<document_id>#<chunk_index>" for every chunk given to the model
    cited_document_ids: list[str] = []  # document_ids the answer actually cites
    filter_document_ids: list[str] = []  # the metadata filter that was applied (empty = none)
    blocked_chunk_ids: list[str] = []  # retrieved but withheld: they tried to instruct the AI
    sources: list[Source] = []


class AgentRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=MAX_QUESTION_CHARS)
    # Optional: turns on long-term memory for this user (recall before, write gate after).
    user_id: str | None = Field(None, max_length=40)


class AgentStep(BaseModel):
    step: int
    type: str  # RECALL | THINK | ACT | OBSERVE | ANSWER | REMEMBER
    text: str | None = None
    tool: str | None = None
    args: dict | None = None
    result: dict | None = None


class PendingDocument(BaseModel):
    document_id: str
    text: str
    reason: str


class AgentResponse(BaseModel):
    answer: str
    model: str
    steps: list[AgentStep]
    llm_calls: int
    tokens_used: int
    cost_usd: float
    pending_documents: list[PendingDocument] = []  # need human approval before /ingest
    memory: dict | None = None  # {user_id, recalled, saved, rejected} when user_id was given


class IngestRequest(BaseModel):
    # Defaults are "" so that missing fields get the same clear 400 error as empty ones.
    text: str = Field("", max_length=MAX_INGEST_CHARS)
    document_id: str = Field("", max_length=200)  # your own ID; re-using it replaces that document
    source: str | None = Field(None, max_length=200)  # e.g. a file name or URL
    metadata: dict[str, str | int | float | bool] = {}  # optional extra fields stored on every chunk


class IngestResponse(BaseModel):
    document_id: str
    chunks_indexed: int
    status: str
    tokens_used: int
    cost_usd: float


def check_output(answer: str) -> None:
    """Guardrail: reject empty or obviously broken model output."""
    if not answer.strip():
        raise HTTPException(
            status_code=422,
            detail="Guardrail blocked the response: model returned an empty answer.",
        )
    if "<script" in answer.lower():
        raise HTTPException(
            status_code=422,
            detail="Guardrail blocked the response: answer contained unsafe markup.",
        )


@app.get("/")
def health() -> dict:
    return {"status": "ok", "model": MODEL, "rag_enabled": rag.is_configured()}


@app.get("/health/pinecone")
def health_pinecone() -> dict:
    """Debug: confirms Pinecone is configured and reachable, and shows how many vectors are stored."""
    return rag.health()


@app.get("/documents")
def documents() -> dict:
    """List stored documents and their chunk counts (used by the UI's filter picker)."""
    if not rag.is_configured():
        raise HTTPException(status_code=503, detail="Pinecone is not configured.")
    try:
        docs = rag.list_documents()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Pinecone error: {type(e).__name__}: {e}")
    return {"documents": docs, "total_chunks": sum(d["chunks"] for d in docs)}


# GET /debug/retrieve: check retrieval on its own. It embeds the question and returns the
# top-k chunks with similarity scores and metadata. It does NOT call the LLM.
# Add &doc=POL-114 (repeatable) to search only those documents.
#
# Example:
#   curl -s 'https://YOUR-SERVICE.onrender.com/debug/retrieve?q=Who%20owns%20the%20policy&k=5&doc=POL-114'
@app.get("/debug/retrieve")
def debug_retrieve(
    q: str = Query(..., max_length=MAX_QUESTION_CHARS, description="The question to search for"),
    k: int = Query(5, ge=1, le=20, description="How many chunks to return"),
    doc: list[str] = Query([], max_length=20, description="Only search these document_ids"),
) -> dict:
    if not q.strip():
        raise HTTPException(status_code=400, detail="'q' is empty: add ?q=your question")
    if not rag.is_configured():
        raise HTTPException(status_code=503, detail="Pinecone is not configured.")
    try:
        matches, tokens = rag.search(client, q, top_k=k, document_ids=doc)
    except OpenAIError as e:
        raise HTTPException(status_code=502, detail=f"OpenAI error: {e}")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Pinecone error: {type(e).__name__}: {e}")
    return {
        "question": q,
        "embedding_model": rag.EMBEDDING_MODEL,
        "top_k": k,
        "filter_document_ids": doc,
        "tokens_used": tokens,
        "cost_usd": round(rag.embedding_cost(tokens), 8),
        "results": [
            {
                "rank": i + 1,
                "score": m["score"],
                "document_id": m["document_id"],
                "chunk_index": m["chunk_index"],
                "source": m["source"],
                "suspicious": m["suspicious"],
                "text": m["text"],
            }
            for i, m in enumerate(matches)
        ],
    }


RESERVED_METADATA ={"document_id", "chunk_index", "source", "text"}


# POST /ingest: split a document into chunks, embed each with text-embedding-3-small,
# and upsert them into Pinecone with metadata (document_id, chunk_index, source).
#
# Example:
#   curl -X POST https://YOUR-SERVICE.onrender.com/ingest \
#     -H 'Content-Type: application/json' \
#     -H 'X-Ingest-Token: <your INGEST_TOKEN>' \
#     -d '{"document_id": "cafe-guide", "text": "Zorblat Cafe opens at 7:15...",
#          "source": "cafe-guide.txt", "metadata": {"author": "Mira"}}'
#
# Response:
#   {"document_id": "cafe-guide", "chunks_indexed": 1, "status": "indexed",
#    "tokens_used": 12, "cost_usd": 0.0}
@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest, x_ingest_token: str | None = Header(default=None)) -> IngestResponse:
    # Wallet safety: only someone who knows INGEST_TOKEN can add documents.
    expected = os.getenv("INGEST_TOKEN")
    if not expected:
        raise HTTPException(status_code=503, detail="Ingest is disabled: INGEST_TOKEN is not set.")
    if not x_ingest_token or not secrets.compare_digest(x_ingest_token, expected):
        raise HTTPException(status_code=401, detail="Missing or wrong X-Ingest-Token header.")
    if not rag.is_configured():
        raise HTTPException(status_code=503, detail="Pinecone is not configured.")

    # Clear 400 errors for empty or unusable input.
    document_id = req.document_id.strip()
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="'text' is empty: send the document text to index.")
    if not document_id:
        raise HTTPException(status_code=400, detail="'document_id' is empty: give the document an ID.")
    if "#" in document_id:
        raise HTTPException(status_code=400, detail="'document_id' must not contain '#'.")
    clash = RESERVED_METADATA & req.metadata.keys()
    if clash:
        raise HTTPException(
            status_code=400, detail=f"'metadata' must not use reserved keys: {sorted(clash)}."
        )

    try:
        chunks, tokens = rag.ingest(
            client, req.text, document_id, req.source or document_id, req.metadata
        )
    except OpenAIError as e:
        raise HTTPException(status_code=502, detail=f"OpenAI error: {e}")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Pinecone error: {type(e).__name__}: {e}")

    return IngestResponse(
        document_id=document_id,
        chunks_indexed=chunks,
        status="indexed",
        tokens_used=tokens,
        cost_usd=round(rag.embedding_cost(tokens), 6),
    )


def build_grounding_prompt(chunks: list[dict], question: str) -> str:
    retrieved_chunks = "\n\n---\n\n".join(CHUNK_TEMPLATE.format(**c) for c in chunks)
    return GROUNDING_PROMPT.format(retrieved_chunks=retrieved_chunks, question=question)


# POST /agent: the Google ADK policy agent (agents/policy_agent.py). Unlike /ask, it plans
# its own steps (search, calculate, search again...) and returns the whole
# Think / Act / Observe trace. Capped at 10 model calls per question.
#
# Example:
#   curl -s -X POST https://YOUR-SERVICE.onrender.com/agent -H "Content-Type: application/json" \
#     -d '{"question": "I drove 120 miles and stayed 2 nights. What can I claim?"}'
@app.post("/agent", response_model=AgentResponse)
async def agent(req: AgentRequest) -> AgentResponse:
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="'question' is empty.")
    if not rag.is_configured():
        raise HTTPException(status_code=503, detail="Pinecone is not configured.")
    from agents.policy_agent import run_agent  # imported lazily: ADK is slow to load

    try:
        result = await run_agent(req.question, user_id=req.user_id)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Agent error: {type(e).__name__}: {e}")
    if not result["answer"]:
        raise HTTPException(status_code=502, detail="Agent stopped without an answer (step limit reached).")
    return AgentResponse(**result)


# --- Long-term memory (memory.py, Pinecone namespace "memory") ------------------------------
# A user_id is a plain name chosen in the UI, not a login: fine for a course demo, not for
# real personal data.
@app.get("/memory/{user_id}")
def get_memory(user_id: str) -> dict:
    import memory

    uid = memory.clean_user_id(user_id)
    if not uid:
        raise HTTPException(status_code=400, detail="user_id is empty.")
    memory.decay(uid)
    return {"user_id": uid, "memories": memory.list_memories(uid)}


@app.delete("/memory/{user_id}")
def forget_all(user_id: str) -> dict:
    import memory

    uid = memory.clean_user_id(user_id)
    return {"user_id": uid, "forgotten": memory.forget(uid)}


@app.delete("/memory/{user_id}/{memory_id}")
def forget_one(user_id: str, memory_id: str) -> dict:
    import memory

    uid = memory.clean_user_id(user_id)
    return {"user_id": uid, "forgotten": memory.forget(uid, memory_id)}


# --- TRACE eval suite (trace_eval.py) ----------------------------------------------------------
# GET  /evals      saved eval results (e.g. "before" and "after" a fix), free to read
# POST /evals/run  run the 20 cases through the agent now and score them. Costs model calls
#                  (about $0.05 per repeat), so it needs the X-Ingest-Token password.
class EvalRunRequest(BaseModel):
    label: str = Field(default="ui-run", max_length=40, pattern=r"^[A-Za-z0-9_-]+$")
    repeat: int = Field(default=1, ge=1, le=3)
    note: str = Field(default="", max_length=200)


_eval_running = False


@app.get("/evals")
def evals() -> dict:
    import trace_eval

    return {"results": trace_eval.list_results(), "checks": trace_eval.CHECK_INFO}


@app.post("/evals/run")
async def evals_run(req: EvalRunRequest, x_ingest_token: str | None = Header(default=None)) -> dict:
    global _eval_running
    expected = os.getenv("INGEST_TOKEN")
    if not expected or not x_ingest_token or not secrets.compare_digest(x_ingest_token, expected):
        raise HTTPException(status_code=401, detail="Running evals costs money: send the X-Ingest-Token password.")
    if _eval_running:
        raise HTTPException(status_code=409, detail="An eval run is already in progress.")
    import trace_eval

    _eval_running = True
    try:
        traces = await trace_eval.run_cases(trace_eval.load_cases(), req.label, repeat=req.repeat)
        return trace_eval.score(req.label, traces, note=req.note or "run from the Streamlit UI")
    finally:
        _eval_running = False


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    messages = [{"role": "user", "content": req.question}]
    sources: list[dict] = []
    blocked_ids: list[str] = []
    embed_tokens = 0

    # RAG: 1) embed the question and 2) retrieve the top-k chunks from Pinecone.
    if rag.is_configured():
        try:
            sources, embed_tokens = rag.search(
                client, req.question, top_k=ASK_TOP_K, document_ids=req.document_ids
            )
        except OpenAIError as e:
            raise HTTPException(status_code=502, detail=f"OpenAI error: {e}")
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Pinecone error: {type(e).__name__}: {e}")

        # Prompt-injection guard: chunks that try to instruct the AI never reach the model.
        blocked_ids = [f"{s['document_id']}#{s['chunk_index']}" for s in sources if s["suspicious"]]
        sources = [s for s in sources if not s["suspicious"]]

        if not sources:
            # Nothing stored to answer from: refuse without paying for an LLM call.
            check_output("   " if req.force_bad else REFUSAL)
            return AskResponse(
                answer=REFUSAL,
                model=MODEL,
                tokens_used=embed_tokens,
                cost_usd=round(rag.embedding_cost(embed_tokens), 6),
                filter_document_ids=req.document_ids,
                blocked_chunk_ids=blocked_ids,
            )
        # 3) Ground the model: the template (context + question) replaces the bare question.
        messages = [{"role": "user", "content": build_grounding_prompt(sources, req.question)}]

    # 4) The Session 1 generation path, unchanged.
    try:
        completion = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            max_tokens=MAX_OUTPUT_TOKENS,
        )
    except OpenAIError as e:
        # Pass OpenAI's error message back (e.g. quota or invalid key)
        raise HTTPException(status_code=502, detail=str(e))

    answer = completion.choices[0].message.content or ""
    if req.force_bad:
        answer = "   "  # simulate a broken output

    check_output(answer)

    usage = completion.usage
    prompt_tokens = usage.prompt_tokens if usage else 0
    completion_tokens = usage.completion_tokens if usage else 0
    cost = (
        prompt_tokens * PRICE_INPUT_PER_M + completion_tokens * PRICE_OUTPUT_PER_M
    ) / 1_000_000 + rag.embedding_cost(embed_tokens)

    # 5) tokens_used / cost_usd cover the question embedding AND the LLM call.
    # 6) Report which chunks were retrieved and which documents the answer cites.
    retrieved_ids = [f"{s['document_id']}#{s['chunk_index']}" for s in sources]
    # The template doesn't fix a citation format, so look for each document_id anywhere in the answer.
    cited = [
        d
        for d in dict.fromkeys(s["document_id"] for s in sources)
        if re.search(rf"(?<![\w-]){re.escape(d)}(?![\w-])", answer)
    ]

    return AskResponse(
        answer=answer,
        model=MODEL,
        tokens_used=prompt_tokens + completion_tokens + embed_tokens,
        cost_usd=round(cost, 6),
        retrieved_chunk_ids=retrieved_ids,
        cited_document_ids=cited,
        filter_document_ids=req.document_ids,
        blocked_chunk_ids=blocked_ids,
        sources=[Source(**s) for s in sources],
    )
