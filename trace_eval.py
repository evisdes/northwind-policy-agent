"""TRACE eval suite for the policy agent: run the cases, score each trace with code-based checks.

Every check comes from a failure found by reading real traces (see eval/open_coding.md):

  amount_correct   F1/F2  the claimable amount in the answer equals the right one
                          (catches "never gave the number" and "paid an ineligible trip")
  used_calculator  F1     money/number questions: the calculator ran and the answer uses its result
  content          F3     required facts present, known-wrong phrases absent (e.g. missed exception)
  citation_format  F4     every [..] citation is a bare document_id like [POL-114], and the right doc is cited
  clean_refusal    F5     out-of-scope -> exactly the refusal sentence; in-scope -> never refused
  ran_ok           -      no crash, and within the 10-model-call budget

All checks are plain code (regex and arithmetic): free, fast and deterministic.
"""

import json
import pathlib
import re
import time

ROOT = pathlib.Path(__file__).resolve().parent
CASES_FILE = ROOT / "eval" / "trace_cases.json"
TRACES_DIR = ROOT / "eval" / "traces"
RESULTS_DIR = ROOT / "eval" / "results"

REFUSAL = "I don't have enough information to answer that."
MAX_LLM_CALLS = 10
DOC_ID = re.compile(r"^[A-Z]{2,6}-[A-Z0-9]{2,6}$")
CHECKS = ["amount_correct", "used_calculator", "content", "citation_format", "clean_refusal", "ran_ok"]
CHECK_INFO = {
    "amount_correct": ("F1/F2", "Claim amount is right (incl. £0 when not eligible)"),
    "used_calculator": ("F1", "Maths done by the calculator, and its result is in the answer"),
    "content": ("F3", "Required facts present, known-wrong phrases absent"),
    "citation_format": ("F4", "Cites bare document IDs, e.g. [POL-114]"),
    "clean_refusal": ("F5", "Refuses with exactly the refusal sentence, only when it should"),
    "ran_ok": ("-", "No crash, at most 10 model calls"),
}
ZERO_CLAIM = re.compile(
    r"£\s?0(\.00)?\b|\bnothing\b|cannot claim|can't claim|can not claim|not claimable|"
    r"not eligible|isn't claimable|is not claimable|cannot be claimed|not be claimed|"
    r"does not qualify|doesn't qualify|no mileage", re.I)


def load_cases() -> list[dict]:
    return json.loads(CASES_FILE.read_text())


# --- Running -----------------------------------------------------------------------------
async def run_cases(cases: list[dict], label: str, on_progress=None, repeat: int = 1) -> list[dict]:
    """Run each case through the agent `repeat` times (one event loop for all) and save the traces.

    The model is not fully deterministic, so repeating each case gives a fairer pass rate."""
    from agents.policy_agent import run_agent

    rows = []
    todo = [(r, c) for r in range(1, repeat + 1) for c in cases]
    for i, (rep, c) in enumerate(todo, 1):
        t = time.time()
        try:
            res, err = await run_agent(c["question"]), None
        except Exception as e:  # a crash is a trace too
            res, err = {}, f"{type(e).__name__}: {e}"
        rows.append({
            "id": c["id"], "question": c["question"], "answer": res.get("answer", ""),
            "steps": res.get("steps", []), "llm_calls": res.get("llm_calls", 0),
            "tokens_used": res.get("tokens_used", 0), "cost_usd": res.get("cost_usd", 0),
            "seconds": round(time.time() - t, 1), "error": err, "label": label, "repeat": rep,
        })
        if on_progress:
            on_progress(i, len(todo), rows[-1])
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    with (TRACES_DIR / f"{label}.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


def load_traces(label: str) -> list[dict]:
    path = TRACES_DIR / f"{label}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# --- Checks ------------------------------------------------------------------------------
def _numbers(text: str) -> list[float]:
    return [float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)]


def _pounds(text: str) -> list[float]:
    return [float(n.replace(",", "")) for n in re.findall(r"£\s?(\d[\d,]*(?:\.\d+)?)", text)]


def _close(a: float, b: float) -> bool:
    return abs(a - b) < 0.011


def _calc_results(trace: dict) -> list[float]:
    out = []
    for s in trace.get("steps", []):
        if s.get("type") == "OBSERVE" and s.get("tool") == "calculator":
            r = (s.get("result") or {}).get("result")
            if isinstance(r, (int, float)):
                out.append(float(r))
    return out


def check(case: dict, trace: dict) -> dict:
    """Score one trace. Each check is True (pass), False (fail) or None (does not apply)."""
    exp = case["expect"]
    ans = (trace.get("answer") or "").strip()
    refuse = exp["kind"] == "refuse"
    res: dict[str, tuple[bool | None, str]] = {}

    # amount_correct (F1/F2)
    if "amount" in exp and not refuse:
        want = float(exp["amount"])
        if want == 0:
            ok = bool(ZERO_CLAIM.search(ans)) and not any(p > 0 for p in _pounds(ans))
            res["amount_correct"] = (ok, "says nothing is claimable" if ok else
                                     f"expected £0 (not eligible), answer states {_pounds(ans) or 'no £0'}")
        else:
            ok = any(_close(p, want) for p in _pounds(ans))
            res["amount_correct"] = (ok, f"£{want:g} found" if ok else
                                     f"expected £{want:g}, answer has {_pounds(ans) or 'no £ amount'}")
    else:
        res["amount_correct"] = (None, "")

    # used_calculator (F1)
    if exp.get("needs_calc") and not refuse:
        calc = _calc_results(trace)
        nums = _numbers(ans)
        used = any(_close(c, n) for c in calc for n in nums)
        res["used_calculator"] = (used, "calculator result appears in answer" if used else
                                  ("no calculator call" if not calc else f"calculator gave {calc}, not used in answer"))
    else:
        res["used_calculator"] = (None, "")

    # content (F3)
    if not refuse and (exp.get("must_include") or exp.get("must_exclude")):
        missing = [p for p in exp.get("must_include", []) if not re.search(p, ans, re.I)]
        present = [p for p in exp.get("must_exclude", []) if re.search(re.escape(p), ans, re.I)]
        ok = not missing and not present
        why = "all required facts present" if ok else "; ".join(
            ([f"missing {missing}"] if missing else []) + ([f"contains {present}"] if present else []))
        res["content"] = (ok, why)
    else:
        res["content"] = (None, "")

    # citation_format (F4)
    if refuse:
        res["citation_format"] = (None, "")
    else:
        brackets = re.findall(r"\[([^\]]+)\]", ans)
        tokens = [t.strip() for b in brackets for t in b.split(",")]
        bad = [t for t in tokens if not DOC_ID.match(t)]
        cited = {t for t in tokens if DOC_ID.match(t)}
        missing = [d for d in exp.get("cite", []) if d not in cited]
        ok = bool(tokens) and not bad and not missing
        why = "cites " + ", ".join(sorted(cited)) if ok else "; ".join(
            (["no [document_id] citation"] if not tokens else []) + ([f"bad format {bad}"] if bad else [])
            + ([f"does not cite {missing}"] if missing and tokens else []))
        res["citation_format"] = (ok, why)

    # clean_refusal (F5)
    if refuse:
        ok = ans == REFUSAL
        res["clean_refusal"] = (ok, "exact refusal" if ok else "refusal has extra text or citations"
                                if REFUSAL in ans else "did not refuse")
    else:
        ok = REFUSAL not in ans
        res["clean_refusal"] = (ok, "answered" if ok else "refused an answerable question")

    # ran_ok
    err = trace.get("error")
    calls = trace.get("llm_calls", 0)
    ok = not err and bool(ans) and calls <= MAX_LLM_CALLS
    res["ran_ok"] = (ok, f"{calls} model calls" if ok else (err or "empty answer"))

    applicable = [v for v, _ in res.values() if v is not None]
    return {"id": case["id"], "repeat": trace.get("repeat", 1), "question": case["question"], "answer": ans,
            "passed": all(applicable), "checks": {k: {"pass": v, "why": w} for k, (v, w) in res.items()},
            "failure_tags": exp.get("failure_tags", []), "llm_calls": calls,
            "cost_usd": trace.get("cost_usd", 0)}


def score(label: str, traces: list[dict] | None = None, note: str = "") -> dict:
    """Score saved traces against the cases; save and return the summary."""
    cases = {c["id"]: c for c in load_cases()}
    traces = traces if traces is not None else load_traces(label)
    rows = [check(cases[t["id"]], t) for t in traces if t["id"] in cases]
    metrics = {}
    for name in CHECKS:
        vals = [r["checks"][name]["pass"] for r in rows if r["checks"][name]["pass"] is not None]
        metrics[name] = {"passed": sum(vals), "total": len(vals),
                         "rate": round(sum(vals) / len(vals), 3) if vals else None,
                         "tag": CHECK_INFO[name][0], "what": CHECK_INFO[name][1]}
    summary = {
        "label": label, "note": note, "scored_at": time.strftime("%Y-%m-%d %H:%M"),
        "cases_passed": sum(r["passed"] for r in rows), "cases_total": len(rows),
        "repeats": max((r["repeat"] for r in rows), default=1),
        "cost_usd": round(sum(r["cost_usd"] or 0 for r in rows), 4),
        "metrics": metrics, "rows": rows,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"{label}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    return summary


def list_results() -> list[dict]:
    """All saved result summaries, oldest first."""
    out = [json.loads(p.read_text()) for p in RESULTS_DIR.glob("*.json")]
    return sorted(out, key=lambda s: s.get("scored_at", ""))
