"""Run every question in eval/trace_cases.json through the real agent and save the full traces.

Each line of the output file is one run: question, final answer, every Think/Act/Observe step,
model calls, tokens and cost. These are the raw material for open coding (reading the traces
and writing down what went wrong) and for the eval checks.

    .venv/bin/python scripts/collect_traces.py --label baseline
    .venv/bin/python scripts/collect_traces.py --api https://YOUR-SERVICE.onrender.com --label prod

Without --api the agent runs in this process (no server needed). Cost: about $0.10 for 20 runs.
"""

import argparse
import asyncio
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CASES = ROOT / "eval" / "trace_cases.json"
OUT_DIR = ROOT / "eval" / "traces"


async def _run_local(question: str) -> dict:
    from agents.policy_agent import run_agent
    return await run_agent(question)


def _run_api(api: str, question: str) -> dict:
    import httpx
    r = httpx.post(f"{api.rstrip('/')}/agent", json={"question": question}, timeout=180)
    r.raise_for_status()
    return r.json()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="baseline")
    ap.add_argument("--api", default="", help="call a deployed API instead of running locally")
    ap.add_argument("--only", default="", help="comma-separated case IDs, e.g. T01,T04")
    args = ap.parse_args()

    cases = json.loads(CASES.read_text())
    if args.only:
        keep = set(args.only.split(","))
        cases = [c for c in cases if c["id"] in keep]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{args.label}.jsonl"
    total_cost = 0.0
    with out.open("w") as f:
        for c in cases:
            t = time.time()
            try:
                res = _run_api(args.api, c["question"]) if args.api else asyncio.run(_run_local(c["question"]))
                err = None
            except Exception as e:  # a crash is a trace too
                res, err = {"answer": "", "steps": [], "llm_calls": 0, "tokens_used": 0, "cost_usd": 0}, str(e)
            row = {
                "id": c["id"], "question": c["question"], "answer": res.get("answer", ""),
                "steps": res.get("steps", []), "llm_calls": res.get("llm_calls", 0),
                "tokens_used": res.get("tokens_used", 0), "cost_usd": res.get("cost_usd", 0),
                "seconds": round(time.time() - t, 1), "error": err, "label": args.label,
            }
            total_cost += row["cost_usd"] or 0
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{c['id']}  {row['seconds']:>5}s  {row['answer'][:110]!r}", flush=True)
    print(f"\nSaved {len(cases)} traces to {out.relative_to(ROOT)}  (cost ${total_cost:.4f})")


if __name__ == "__main__":
    main()
