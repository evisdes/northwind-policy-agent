"""A small Google ADK model adapter that calls OpenAI directly with the `openai` SDK.

Why not ADK's LiteLlm? LiteLLM alone takes 250-300 MB of memory to load, which pushes the
API past the 512 MB limit of Render's free plan and crashes it on the first /agent call.
The `openai` SDK is already loaded by the app, so this adapter costs almost nothing.

It translates ADK's request (system instruction, conversation, tool definitions) into a
Chat Completions call, and the reply (text or one tool call) back into an ADK response.
"""

import json
import uuid
from typing import AsyncGenerator

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from openai import AsyncOpenAI

import asyncio

_clients: dict[int, AsyncOpenAI] = {}


def _openai() -> AsyncOpenAI:
    """One client per event loop: an async client's connections belong to the loop that
    opened them, so reusing it after asyncio.run() starts a new loop fails ("Event loop is closed")."""
    loop_id = id(asyncio.get_running_loop())
    if loop_id not in _clients:
        _clients.clear()  # old loops are gone; don't keep their clients around
        _clients[loop_id] = AsyncOpenAI()
    return _clients[loop_id]


def _tools(req: LlmRequest) -> list[dict]:
    tools = []
    for tool in (req.config.tools if req.config else None) or []:
        for fd in getattr(tool, "function_declarations", None) or []:
            if fd.parameters_json_schema:
                params = dict(fd.parameters_json_schema)
            elif fd.parameters:
                params = fd.parameters.model_dump(mode="json", exclude_none=True)
            else:
                params = {"type": "object", "properties": {}}
            tools.append({"type": "function", "function": {
                "name": fd.name, "description": fd.description or "", "parameters": params}})
    return tools


def _system_text(req: LlmRequest) -> str:
    si = req.config.system_instruction if req.config else None
    if si is None:
        return ""
    if isinstance(si, str):
        return si
    parts = si.parts if isinstance(si, types.Content) else si
    return "\n".join(p.text for p in parts if getattr(p, "text", None))


def _messages(req: LlmRequest) -> list[dict]:
    msgs: list[dict] = []
    system = _system_text(req)
    if system:
        msgs.append({"role": "system", "content": system})
    for content in req.contents:
        text = "\n".join(p.text for p in content.parts or [] if p.text and not p.thought)
        calls = [p.function_call for p in content.parts or [] if p.function_call]
        results = [p.function_response for p in content.parts or [] if p.function_response]
        if content.role == "model":
            msg: dict = {"role": "assistant", "content": text or None}
            if calls:
                msg["tool_calls"] = [{"id": c.id, "type": "function", "function": {
                    "name": c.name, "arguments": json.dumps(c.args or {})}} for c in calls]
            if text or calls:
                msgs.append(msg)
        else:
            for r in results:
                msgs.append({"role": "tool", "tool_call_id": r.id,
                             "content": json.dumps(r.response, default=str)})
            if text:
                msgs.append({"role": "user", "content": text})
    return msgs


class OpenAIChat(BaseLlm):
    """ADK model backed by OpenAI Chat Completions, e.g. OpenAIChat(model="gpt-4.1-mini")."""

    parallel_tool_calls: bool = False

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        kwargs: dict = {"model": self.model, "messages": _messages(llm_request)}
        tools = _tools(llm_request)
        if tools:
            kwargs["tools"] = tools
            kwargs["parallel_tool_calls"] = self.parallel_tool_calls
        cfg = llm_request.config
        if cfg and cfg.temperature is not None:
            kwargs["temperature"] = cfg.temperature
        if cfg and cfg.max_output_tokens:
            kwargs["max_tokens"] = cfg.max_output_tokens

        resp = await _openai().chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        parts: list[types.Part] = []
        if msg.content:
            parts.append(types.Part(text=msg.content))
        for call in msg.tool_calls or []:
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            parts.append(types.Part(function_call=types.FunctionCall(
                id=call.id or f"call_{uuid.uuid4().hex[:12]}", name=call.function.name, args=args)))
        usage = None
        if resp.usage:
            usage = types.GenerateContentResponseUsageMetadata(
                prompt_token_count=resp.usage.prompt_tokens,
                candidates_token_count=resp.usage.completion_tokens,
                total_token_count=resp.usage.total_tokens,
            )
        yield LlmResponse(content=types.Content(role="model", parts=parts),
                          usage_metadata=usage, turn_complete=True)
