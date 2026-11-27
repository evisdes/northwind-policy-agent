"""Minimal Streamlit front end for the RAG API.

All RAG work (chunking, embeddings, Pinecone, grounding, citations) happens in the
FastAPI service. This UI only calls POST /ingest and POST /ask and displays the results.

Run locally:
    API_URL=https://your-service.onrender.com .venv/bin/streamlit run ui/streamlit_app.py
"""

import os

import requests
import streamlit as st

DEFAULT_API_URL = os.getenv("API_URL", "http://localhost:8000")
REFUSAL_MARKER = "don't have enough information"

st.set_page_config(page_title="RAG Assistant", page_icon="📚", layout="centered")


@st.cache_data(ttl=60, show_spinner=False)
def fetch_document_ids(api_url: str) -> list[str]:
    """Stored document_ids from GET /documents, for the filter picker (cached for a minute)."""
    try:
        r = requests.get(f"{api_url}/documents", timeout=60)
        r.raise_for_status()
        return [d["document_id"] for d in r.json()["documents"]]
    except (requests.RequestException, ValueError, KeyError):
        return []


def show_error(r: requests.Response) -> None:
    try:
        detail = r.json().get("detail", r.text)
    except ValueError:
        detail = r.text
    if r.status_code == 422 and "Guardrail" in str(detail):
        st.warning(f"🛡️ {detail}")
    else:
        st.error(f"API error {r.status_code}: {detail}")


# --- Sidebar: where the API is, and the ingest password -------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    api_url = st.text_input(
        "API URL",
        value=DEFAULT_API_URL,
        help="Your FastAPI service, e.g. https://your-service.onrender.com. Defaults to the API_URL env var.",
    ).rstrip("/")
    ingest_token = st.text_input(
        "Ingest password (INGEST_TOKEN)",
        type="password",
        help="Only needed to add documents. It is sent to the API and not stored here.",
    )
    if st.button("Check connection"):
        try:
            h = requests.get(f"{api_url}/health/pinecone", timeout=60).json()
            if h.get("pinecone") == "ok":
                st.success(f"Connected · {h['vector_count']} chunks in `{h['index']}`")
            else:
                st.warning(f"API reachable, Pinecone: {h.get('pinecone')}. {h.get('detail', '')}")
        except (requests.RequestException, ValueError) as e:
            st.error(f"Could not reach {api_url}: {e}")
    st.caption("Free Render services sleep when idle; the first call can take up to a minute.")

st.title("📚 RAG Assistant")
st.caption(f"Backend: `{api_url}` · answers come only from ingested documents")

ask_tab, agent_tab, ingest_tab = st.tabs(["💬 Ask", "🤖 Agent", "📄 Ingest"])

# --- Ask: POST /ask --------------------------------------------------------------------
with ask_tab:
    question = st.text_area("Question", placeholder="e.g. What is the mileage rate for business travel?")
    doc_filter = st.multiselect(
        "Search only these documents (optional metadata filter)",
        options=fetch_document_ids(api_url),
        placeholder="All documents",
        help="Leave empty to search everything. Pick documents to restrict retrieval to them.",
    )
    force_bad = st.checkbox("force_bad (demo: show the guardrail catching a bad output)")

    if st.button("Ask", type="primary", disabled=not question.strip()):
        with st.spinner("Retrieving and answering…"):
            try:
                r = requests.post(
                    f"{api_url}/ask",
                    json={"question": question, "force_bad": force_bad, "document_ids": doc_filter},
                    timeout=90,
                )
            except requests.RequestException as e:
                st.error(f"Could not reach the API: {e}")
                st.stop()

        if not r.ok:
            show_error(r)
        else:
            data = r.json()
            cited = data.get("cited_document_ids", [])
            refused = REFUSAL_MARKER in data["answer"].lower() and not cited
            if data.get("filter_document_ids"):
                st.caption("🔎 Filtered to: " + ", ".join(f"`{d}`" for d in data["filter_document_ids"]))

            if refused:
                st.warning(f"🚫 **Refused: not in the documents**\n\n{data['answer']}")
            else:
                st.success(data["answer"])
                if cited:
                    st.markdown("**Cited documents:** " + " ".join(f"`{d}`" for d in cited))
                else:
                    st.info("The answer did not cite a document_id.")

            c1, c2, c3 = st.columns(3)
            c1.metric("Model", data["model"])
            c2.metric("Tokens used", data["tokens_used"])
            c3.metric("Cost (USD)", f"${data['cost_usd']:.6f}")

            if data.get("sources"):
                st.subheader("Retrieved chunks")
                st.caption("✅ = from a document the answer cites. Score = similarity (higher is closer).")
                for s in data["sources"]:
                    chunk_id = f"{s['document_id']}#{s['chunk_index']}"
                    mark = "✅" if s["document_id"] in cited else "▫️"
                    with st.expander(f"{mark} `{chunk_id}` · {s['source']} · score {s['score']}"):
                        st.text(s["text"])

            with st.expander("Raw JSON response"):
                st.json(data)

# --- Agent: POST /agent ----------------------------------------------------------------
STEP_STYLE = {
    "RECALL": "📥 Recall from memory",
    "THINK": "🧠 Think",
    "ACT": "🛠️ Act",
    "OBSERVE": "👀 Observe",
    "ANSWER": "✅ Answer",
    "REMEMBER": "💾 Write gate",
}


def fetch_memories(user: str) -> list[dict]:
    try:
        r = requests.get(f"{api_url}/memory/{user}", timeout=60)
        return r.json().get("memories", []) if r.ok else []
    except (requests.RequestException, ValueError):
        return []


with agent_tab:
    st.write(
        "The agent plans its own steps: it decides which tools to use (search, calculator…), "
        "looks at each result, and stops when it has enough to answer."
    )
    st.caption(
        "Agent, not workflow: questions need different numbers of searches and sometimes a "
        "calculation, so the model chooses the steps. Ingest stays a fixed workflow."
    )

    # --- Long-term memory: who is talking, and what is remembered about them ---------------
    user_name = st.text_input(
        "Your name (turns on memory across sessions)",
        placeholder="e.g. Alex",
        help="The agent remembers stable facts about you (role, base office, how you travel, "
        "preferences) and recalls them in later sessions. Leave empty for no memory.",
    ).strip()
    if user_name:
        mems = fetch_memories(user_name)
        with st.expander(f"🧠 What I remember about {user_name} ({len(mems)})", expanded=True):
            if not mems:
                st.caption("Nothing yet. Tell me something lasting about yourself, e.g. your role or base office.")
            for m in mems:
                a, b = st.columns([5, 1])
                a.markdown(f"- **{m['fact']}**  \n  <small>{m['category']} · from your message: "
                           f"“{(m.get('source_excerpt') or '')[:80]}…”</small>", unsafe_allow_html=True)
                if b.button("Forget", key=f"forget_{m['id']}"):
                    requests.delete(f"{api_url}/memory/{user_name}/{m['id']}", timeout=60)
                    st.rerun()
            if mems and st.button("Forget everything about me"):
                requests.delete(f"{api_url}/memory/{user_name}", timeout=60)
                st.rerun()

    agent_q = st.text_area(
        "Question for the agent",
        placeholder="e.g. I drove 120 miles to a customer and stayed 2 nights. What can I claim?",
        key="agent_q",
    )
    if st.button("Run agent", type="primary", disabled=not agent_q.strip()):
        with st.spinner("Agent is thinking and using tools…"):
            try:
                r = requests.post(
                    f"{api_url}/agent",
                    json={"question": agent_q, "user_id": user_name or None},
                    timeout=240,
                )
            except requests.RequestException as e:
                st.error(f"Could not reach the API: {e}")
                st.stop()
        if r.ok:
            st.session_state["agent_result"] = r.json()
        else:
            st.session_state.pop("agent_result", None)
            show_error(r)

    res = st.session_state.get("agent_result")
    if res:
        if REFUSAL_MARKER in res["answer"].lower():
            st.warning(f"🚫 **Refused: not in the documents**\n\n{res['answer']}")
        else:
            st.success(res["answer"])
        c1, c2, c3 = st.columns(3)
        c1.metric("Model calls", res["llm_calls"])
        c2.metric("Tokens used", res["tokens_used"])
        c3.metric("Cost (USD)", f"${res['cost_usd']:.6f}")

        mem = res.get("memory")
        if mem:
            if mem["recalled"]:
                st.info("📥 **Recalled from earlier sessions:** "
                        + "; ".join(m["fact"].rstrip(".") for m in mem["recalled"]))
            else:
                st.caption("📥 Nothing remembered yet for this user.")
            if mem["saved"]:
                st.success("💾 **Saved to memory:** " + "; ".join(
                    s["fact"].rstrip(".") + (f" (replaces: {s['replaced']})" if s.get("replaced") else "")
                    for s in mem["saved"]))
            for rj in mem["rejected"]:
                st.caption(f"🚫 Not saved by the write gate: “{rj['fact']}”, {rj['reason']}")

        st.subheader("Decision loop")
        for s in res["steps"]:
            label = STEP_STYLE.get(s["type"], s["type"])
            if s["type"] in ("RECALL", "REMEMBER"):
                with st.expander(f"{s['step']}. {label}"):
                    st.json(s.get("result") or {})
                continue
            if s["type"] in ("THINK", "ANSWER"):
                st.markdown(f"**{s['step']}. {label}**")
                if s["type"] == "THINK":
                    st.info(s["text"])
                else:
                    st.markdown(s["text"])
            elif s["type"] == "ACT":
                st.markdown(f"**{s['step']}. {label}:** `{s['tool']}`")
                st.json(s.get("args") or {}, expanded=True)
            else:
                with st.expander(f"{s['step']}. {label}: result of `{s['tool']}`"):
                    st.json(s.get("result") or {})

        # Human-in-the-loop: nothing proposed by the agent is stored until a person approves it.
        for i, doc in enumerate(res.get("pending_documents", [])):
            st.subheader("✋ Waiting for your approval")
            st.write(f"The agent wants to add **`{doc['document_id']}`** to the knowledge base: {doc['reason']}")
            st.text_area("Proposed text", doc["text"], key=f"pending_text_{i}", disabled=True)
            a, b = st.columns(2)
            if a.button("✅ Approve and ingest", key=f"approve_{i}", disabled=not ingest_token):
                r = requests.post(
                    f"{api_url}/ingest",
                    json={"document_id": doc["document_id"], "text": doc["text"], "source": "agent-proposal"},
                    headers={"X-Ingest-Token": ingest_token},
                    timeout=180,
                )
                if r.ok:
                    st.success(f"Approved by you and stored: {r.json()['chunks_indexed']} chunks.")
                    res["pending_documents"] = []
                else:
                    show_error(r)
            if b.button("❌ Reject", key=f"reject_{i}"):
                res["pending_documents"] = []
                st.info("Rejected. Nothing was stored.")
            if not ingest_token:
                st.caption("Enter the ingest password in the sidebar to approve.")

# --- Ingest: POST /ingest --------------------------------------------------------------
with ingest_tab:
    st.write("Add or replace a document. Re-using a document_id replaces that document's chunks.")
    document_id = st.text_input("document_id", placeholder="e.g. POL-101")
    source = st.text_input("Source / file name (optional)", placeholder="e.g. handbook.txt")
    text = st.text_area("Document text", height=220)
    uploaded = st.file_uploader("…or upload a .txt / .md file instead", type=["txt", "md"])
    if uploaded is not None:
        text = uploaded.read().decode("utf-8", errors="ignore")
        source = source or uploaded.name
        st.caption(f"Using {uploaded.name} ({len(text):,} characters)")

    if not ingest_token:
        st.info("Enter the ingest password in the sidebar to enable ingesting.")
    if st.button(
        "Ingest", type="primary", disabled=not (ingest_token and document_id.strip() and text.strip())
    ):
        with st.spinner("Chunking, embedding and storing…"):
            try:
                r = requests.post(
                    f"{api_url}/ingest",
                    json={"document_id": document_id, "source": source or None, "text": text},
                    headers={"X-Ingest-Token": ingest_token},
                    timeout=180,
                )
            except requests.RequestException as e:
                st.error(f"Could not reach the API: {e}")
                st.stop()
        if r.ok:
            d = r.json()
            st.success(
                f"✅ {d['status']}: **{d['chunks_indexed']} chunks** stored for `{d['document_id']}` "
                f"({d['tokens_used']} tokens, ${d['cost_usd']:.6f})"
            )
            st.json(d)
        else:
            show_error(r)
