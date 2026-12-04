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
        help="Only needed to add documents or run evals. It is sent to the API and not stored here.",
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

ask_tab, agent_tab, ingest_tab, evals_tab = st.tabs(["💬 Ask", "🤖 Agent", "📄 Ingest", "📊 Evals"])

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


# --- Evals: GET /evals, POST /evals/run (TRACE suite, trace_eval.py) ---------------------
def _pct(m: dict | None) -> str:
    if not m or m.get("rate") is None:
        return "–"
    return f"{m['rate'] * 100:.0f}% ({m['passed']}/{m['total']})"


with evals_tab:
    st.caption(
        "TRACE: 20 real questions run through the agent, each scored by code-based checks. "
        "Every check comes from a failure found by reading real traces."
    )
    try:
        r = requests.get(f"{api_url}/evals", timeout=60)
        r.raise_for_status()
        results = r.json()["results"]
    except (requests.RequestException, ValueError, KeyError) as e:
        st.error(f"Could not load eval results: {e}")
        results = []

    if results:
        labels = [x["label"] for x in results]
        by_label = {x["label"]: x for x in results}
        c1, c2 = st.columns(2)
        before_label = c1.selectbox("Before", labels, index=labels.index("before") if "before" in labels else 0)
        after_label = c2.selectbox(
            "After", labels, index=labels.index("after") if "after" in labels else len(labels) - 1)
        b, a = by_label[before_label], by_label[after_label]

        m1, m2, m3 = st.columns(3)
        rate_b = b["cases_passed"] / max(b["cases_total"], 1)
        rate_a = a["cases_passed"] / max(a["cases_total"], 1)
        m1.metric("Runs fully passing", f"{a['cases_passed']}/{a['cases_total']}",
                  f"{(rate_a - rate_b) * 100:+.0f} pts vs before")
        top_b, top_a = b["metrics"]["amount_correct"], a["metrics"]["amount_correct"]
        m2.metric("Top failure: claim amount right", f"{top_a['rate'] * 100:.0f}%",
                  f"{(top_a['rate'] - top_b['rate']) * 100:+.0f} pts")
        m3.metric("Cost of the after run", f"${a['cost_usd']:.3f}",
                  help=f"{a.get('repeats', 1)} run(s) per question, {a['cases_total']} agent runs in total")

        rows = []
        for name, m in a["metrics"].items():
            mb = b["metrics"].get(name)
            change = "–"
            if mb and mb.get("rate") is not None and m.get("rate") is not None:
                change = f"{(m['rate'] - mb['rate']) * 100:+.0f} pts"
            rows.append({"Check": name, "Failure": m["tag"], f"Before: {before_label}": _pct(mb),
                         f"After: {after_label}": _pct(m), "Change": change})
        st.dataframe(rows, hide_index=True, use_container_width=True)
        with st.expander("What each check tests"):
            for name, m in a["metrics"].items():
                st.markdown(f"- `{name}` ({m['tag']}): {m['what']}")

        chart = {
            "check": list(a["metrics"].keys()) * 2,
            "run": [f"1 before: {before_label}"] * len(a["metrics"]) + [f"2 after: {after_label}"] * len(a["metrics"]),
            "pass rate %": [round((b["metrics"].get(k, {}).get("rate") or 0) * 100) for k in a["metrics"]]
            + [round((m.get("rate") or 0) * 100) for m in a["metrics"].values()],
        }
        st.bar_chart(chart, x="check", y="pass rate %", color="run", stack=False, height=280)
        if a.get("note"):
            st.caption(f"**{after_label}:** {a['note']}  ·  scored {a.get('scored_at', '')}")

        failing = [(row, n, c) for row in a["rows"] for n, c in row["checks"].items() if c["pass"] is False]
        with st.expander(f"❌ Failing checks in '{after_label}' ({len(failing)})"):
            for row, n, c in failing:
                st.markdown(f"**{row['id']}.{row.get('repeat', 1)}** · `{n}` · {c['why']}  \n"
                            f"_{row['question']}_  \n> {' '.join(row['answer'].split())[:300]}")
        with st.expander("🗂️ Failure taxonomy (from reading 20 traces)"):
            st.markdown(
                "- **F1 Unfinished calculation**: right rule, but no final figure, or maths done in its head\n"
                "- **F2 Eligibility condition skipped**: rate applied although its condition fails (40 miles < 50)\n"
                "- **F3 Missed exception**: stops at the first rule and misses the later \"unless...\"\n"
                "- **F4 Citation format drift**: cites chunk ids like `POL-114#6` instead of `[POL-114]`\n"
                "- **F5 Messy refusal**: refusal padded with text and a citation\n\n"
                "Top failure: **F1 + F2, wrong or missing claim amount**."
            )
    else:
        st.info("No eval results yet. Run the suite below or with scripts/run_trace_eval.py.")

    st.divider()
    st.subheader("Run the suite now")
    r1, r2 = st.columns([2, 1])
    run_label = r1.text_input("Label for this run", value="ui-run", max_chars=40)
    repeat = r2.selectbox("Runs per question", [1, 2, 3], index=0)
    st.caption(f"About {repeat * 20} agent calls, ~{repeat * 1.5:.0f} min and ~${repeat * 0.05:.2f}. "
               "Needs the password in the sidebar.")
    if st.button("▶️ Run eval suite", type="primary", disabled=not ingest_token):
        with st.spinner("Running the 20 questions through the agent and scoring them..."):
            try:
                r = requests.post(f"{api_url}/evals/run",
                                  json={"label": run_label, "repeat": repeat},
                                  headers={"X-Ingest-Token": ingest_token}, timeout=900)
            except requests.RequestException as e:
                st.error(f"Could not reach the API: {e}")
                st.stop()
        if r.ok:
            d = r.json()
            st.success(f"✅ {d['label']}: {d['cases_passed']}/{d['cases_total']} runs fully pass (${d['cost_usd']})")
            st.rerun()
        else:
            show_error(r)
