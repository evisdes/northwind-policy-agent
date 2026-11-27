"""Run an ADK agent and record its decision loop as Think / Act / Observe steps.

Every event the ADK runner yields is turned into plain steps:
  THINK   - text the model writes before calling a tool (its plan)
  ACT     - a tool call: tool name + arguments
  OBSERVE - what the tool returned
  ANSWER  - the final reply to the user

Each step is also printed to the log (stdout), so Render's logs show the loop too.
"""

import json
import logging
import uuid

from google.adk.agents import RunConfig
from google.adk.runners import InMemoryRunner
from google.genai import types

log = logging.getLogger("agent")
if not log.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False

# USD per 1M tokens (input, output), OpenAI list prices
PRICES = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
}

MAX_LLM_CALLS = 10  # wallet safety: hard cap on model calls per question (about 1-2 cents max)


def _clean(text: str) -> str:
    """Strip the Plan-ReAct planner's tags, e.g. /*REASONING*/, leaving readable text."""
    for tag in ("PLANNING", "REPLANNING", "REASONING", "ACTION", "FINAL_ANSWER"):
        text = text.replace(f"/*{tag}*/", f"{tag.title()}: " if tag != "ACTION" else "")
    return text.strip()


def _short(value, limit: int = 600) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + "…"


async def run_with_trace(agent, question: str, app_name: str = "agent", model: str = "gpt-4o-mini") -> dict:
    """Run one question through the agent. Returns {answer, steps, llm_calls, tokens_used, cost_usd}."""
    runner = InMemoryRunner(agent=agent, app_name=app_name)
    user_id, session_id = "user", uuid.uuid4().hex
    await runner.session_service.create_session(app_name=app_name, user_id=user_id, session_id=session_id)

    steps: list[dict] = []
    answer, llm_calls, prompt_tokens, output_tokens = "", 0, 0, 0
    run_id = session_id[:6]
    log.info("[%s] QUESTION %s", run_id, question)

    def add(kind: str, **data) -> None:
        steps.append({"step": len(steps) + 1, "type": kind, **data})
        detail = data.get("text") or f"{data.get('tool')}({_short(data.get('args', data.get('result', '')), 300)})"
        log.info("[%s] %-7s %s", run_id, kind, _short(detail, 400))

    message = types.Content(role="user", parts=[types.Part(text=question)])
    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=message,
        run_config=RunConfig(max_llm_calls=MAX_LLM_CALLS),
    ):
        if event.usage_metadata:
            llm_calls += 1
            prompt_tokens += event.usage_metadata.prompt_token_count or 0
            output_tokens += event.usage_metadata.candidates_token_count or 0
        if not event.content or not event.content.parts:
            continue
        parts = event.content.parts
        has_call = any(p.function_call for p in parts)
        for p in parts:
            if p.text and p.text.strip() and getattr(p, "thought", False):
                add("THINK", text=_clean(p.text))  # planner's PLANNING / REASONING text
            elif p.text and p.text.strip():
                if has_call:
                    add("THINK", text=_clean(p.text))
                elif event.is_final_response():
                    answer = _clean(p.text).removeprefix("Final_Answer: ").strip()
                    add("ANSWER", text=answer)
                else:
                    add("THINK", text=_clean(p.text))
            if p.function_call:
                args = dict(p.function_call.args or {})
                why = args.pop("why", None)  # every tool has a required "why": the reason for this step
                if why:
                    add("THINK", text=str(why))
                add("ACT", tool=p.function_call.name, args=args)
            if p.function_response:
                add("OBSERVE", tool=p.function_response.name, result=p.function_response.response)

    await runner.close()
    price_in, price_out = PRICES.get(model, PRICES["gpt-4.1-mini"])
    cost = (prompt_tokens * price_in + output_tokens * price_out) / 1_000_000
    log.info("[%s] DONE    %d model calls, %d tokens, $%.6f", run_id, llm_calls, prompt_tokens + output_tokens, cost)
    return {
        "answer": answer,
        "steps": steps,
        "llm_calls": llm_calls,
        "tokens_used": prompt_tokens + output_tokens,
        "cost_usd": round(cost, 6),
    }
