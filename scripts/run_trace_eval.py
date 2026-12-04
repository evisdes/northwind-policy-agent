"""Run the TRACE eval suite on demand.

    # score traces you already have (free):
    .venv/bin/python scripts/run_trace_eval.py --label baseline --score-only
    # run all 20 cases through the agent again, then score (about $0.05):
    .venv/bin/python scripts/run_trace_eval.py --label after-fix --note "added eligibility rule"

Writes eval/traces/<label>.jsonl and eval/results/<label>.json, and prints a summary table.
"""

import argparse
import asyncio
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

import trace_eval  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--score-only", action="store_true", help="score saved traces, no model calls")
    ap.add_argument("--only", default="", help="comma-separated case IDs")
    ap.add_argument("--repeat", type=int, default=1, help="run each case N times (fairer rates)")
    args = ap.parse_args()

    traces = None
    if not args.score_only:
        cases = trace_eval.load_cases()
        if args.only:
            cases = [c for c in cases if c["id"] in set(args.only.split(","))]
        traces = asyncio.run(trace_eval.run_cases(
            cases, args.label, repeat=args.repeat,
            on_progress=lambda i, n, r: print(f"  {i:>2}/{n} {r['id']}  {r['answer'][:90]!r}", flush=True)))
    s = trace_eval.score(args.label, traces, note=args.note)

    print(f"\n{s['label']}: {s['cases_passed']}/{s['cases_total']} runs fully pass  (cost ${s['cost_usd']})\n")
    for name, m in s["metrics"].items():
        print(f"  {name:<16} {m['tag']:<6} {m['passed']:>2}/{m['total']:<2}  {m['what']}")
    print("\nFailures:")
    for r in s["rows"]:
        for name, c in r["checks"].items():
            if c["pass"] is False:
                print(f"  {r['id']}.{r['repeat']}  {name:<16} {c['why']}")


if __name__ == "__main__":
    main()
