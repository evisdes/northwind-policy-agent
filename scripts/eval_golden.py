"""Golden-set evaluation for the RAG service (Northwind sample docs).

For each question it calls POST /ask on the API and scores:
  - retrieval hit: a chunk containing the evidence sentence is in the top-5 retrieved chunks
  - faithfulness:  every claim in the answer is supported by the retrieved text
                   (judged by gpt-4o-mini; refusals count as faithful since they claim nothing)
  - correctness:   the answer contains the expected fact (or refuses, for the refusal question)

Prints a markdown table you can paste into the README, and saves it to eval/golden_results.md.

Usage (from the project folder):
    .venv/bin/python scripts/eval_golden.py --api https://YOUR-SERVICE.onrender.com
Needs OPENAI_API_KEY in .env for the faithfulness judge (about $0.0005 per full run).
"""

import argparse
import json
import os
import re
from pathlib import Path

import requests
from dotenv import load_dotenv
from openai import OpenAI

REFUSAL_MARKER = "don't have enough information"

# question, expected short answer, expected document_id, evidence sentence (must be in the right chunk),
# and the key terms the answer must contain to count as correct.
GOLDEN_SET = [
    {
        "question": "How many days per week can employees work remotely?",
        "expected": "Up to 3 days per week",
        "doc": "POL-101",
        "evidence": "remotely up to three days per week",
        "must_contain": [["three", "3"]],
    },
    {
        "question": "How much annual leave do employees get?",
        "expected": "28 days plus public holidays",
        "doc": "POL-101",
        "evidence": "Annual leave is 28 days plus public holidays",
        "must_contain": [["28"]],
    },
    {
        "question": "What is the mileage rate for business travel?",
        "expected": "45p per mile (trips over 50 miles)",
        "doc": "POL-114",
        "evidence": "45 pence per mile",
        "must_contain": [["45"]],
    },
    {
        "question": "What is the daily meal allowance when travelling overnight?",
        "expected": "Up to £30 per day",
        "doc": "POL-114",
        "evidence": "up to 30 pounds per day when travelling overnight",
        "must_contain": [["30"]],
    },
    {
        "question": "How quickly must a lost laptop be reported?",
        "expected": "Within 1 hour, to the security desk",
        "doc": "POL-207",
        "evidence": "reported\nwithin one hour",
        "must_contain": [["one hour", "1 hour"]],
    },
    {
        "question": "What is the minimum password length?",
        "expected": "At least 14 characters",
        "doc": "POL-207",
        "evidence": "at least 14 characters",
        "must_contain": [["14"]],
    },
    {
        "question": "What is the WB-9 payload limit?",
        "expected": "25 kg",
        "doc": "SPEC-WB9",
        "evidence": "payload capacity of 25 kg",
        "must_contain": [["25"]],
    },
    {
        "question": "What is the parental leave policy?",
        "expected": "Refuse (not in the documents)",
        "doc": None,  # refusal question
        "evidence": None,
        "must_contain": [],
    },
]

JUDGE_PROMPT = """You check whether an answer is faithful to its context.
Faithful means every factual claim in the answer is stated in the context. Citations like
[document_id: X] are not claims. Reply with JSON only: {{"faithful": true/false, "reason": "<short>"}}

Context:
{context}

Answer:
{answer}"""


def norm(s: str) -> str:
    return " ".join(s.split()).lower()


def judge_faithful(client: OpenAI, answer: str, sources: list[dict]) -> tuple[bool, str]:
    context = "\n\n---\n\n".join(s["text"] for s in sources)
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(context=context, answer=answer)}],
    )
    verdict = json.loads(resp.choices[0].message.content)
    return bool(verdict.get("faithful")), verdict.get("reason", "")


def mark(ok) -> str:
    return "n/a" if ok is None else ("✅" if ok else "❌")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://localhost:8000")
    args = parser.parse_args()
    load_dotenv()
    judge = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    api = args.api.rstrip("/")

    rows, totals = [], {"hit": [0, 0], "faith": [0, 0], "correct": [0, 0]}
    for i, g in enumerate(GOLDEN_SET, 1):
        r = requests.post(f"{api}/ask", json={"question": g["question"]}, timeout=120)
        r.raise_for_status()
        data = r.json()
        answer, sources = data["answer"], data.get("sources", [])
        refused = REFUSAL_MARKER in answer.lower()

        if g["doc"] is None:  # refusal question
            hit = None
            faithful, why = refused, "refused, makes no claims" if refused else "should have refused"
            correct = refused
        else:
            hit_chunks = [
                f"{s['document_id']}#{s['chunk_index']}"
                for s in sources
                if norm(g["evidence"]) in norm(s["text"])
            ]
            hit = bool(hit_chunks)
            faithful, why = (False, "refused") if refused else judge_faithful(judge, answer, sources)
            correct = not refused and all(
                any(t.lower() in answer.lower() for t in options) for options in g["must_contain"]
            )

        for key, val in (("hit", hit), ("faith", faithful), ("correct", correct)):
            if val is not None:
                totals[key][0] += int(val)
                totals[key][1] += 1

        short_answer = re.sub(r"\s*[\[(]\s*document_id.*?[\])]", "", answer).strip().replace("\n", " ")
        cited = ", ".join(data.get("cited_document_ids", [])) or "none"
        rows.append(
            f"| {i} | {g['question']} | {g['expected']} | {g['doc'] or '(refuse)'} | {short_answer} "
            f"| {cited} | {mark(hit)} | {mark(faithful)} | {mark(correct)} |"
        )
        print(f"{i}. hit={mark(hit)} faithful={mark(faithful)} correct={mark(correct)}  {g['question']}")
        if not faithful:
            print(f"   judge: {why}")

    pct = lambda k: f"{totals[k][0]}/{totals[k][1]}"
    table = "\n".join(
        [
            "| # | Question | Expected answer | Expected doc | Actual answer (live) | Cited | Retrieval hit (top-5) | Faithful | Correct |",
            "|---|---|---|---|---|---|---|---|---|",
            *rows,
            f"| | **Total** | | | | | **{pct('hit')}** | **{pct('faith')}** | **{pct('correct')}** |",
        ]
    )
    out = Path("eval/golden_results.md")
    out.parent.mkdir(exist_ok=True)
    out.write_text(table + "\n")
    print("\n" + table + f"\n\nSaved to {out}")


if __name__ == "__main__":
    main()
