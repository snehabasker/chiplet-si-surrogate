"""Agent loop: one tool-execution core, three model backends.

* AnthropicBackend - Claude via the Messages API (manual tool-use loop; the assistant turn,
  thinking blocks included, is appended back unchanged every iteration).
* OllamaBackend    - a local model through Ollama's native /api/chat tool calling.
* ScriptedBackend  - replays fixed tool calls: deterministic, offline, used by the
  --check-only eval and the tests.

All three produce the same AgentRun record, so evaluation does not care which ran.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from .prompts import PROMPT_VERSION, SYSTEM_PROMPT, TOOLS
from .tools import Session, ToolError

MAX_TURNS = 12
DEFAULT_CLAUDE_MODEL = "claude-opus-5-5"
DEFAULT_OLLAMA_MODEL = "qwen2.5:7b"
# Models that accept the server-side refusal fallback ("default" routes by category).
_FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5",
                    "claude-sonnet-5-5"}


@dataclass
class ToolCall:
    name: str
    input: dict
    result: dict | None = None
    error: str | None = None


@dataclass
class AgentRun:
    provider: str
    model: str
    question: str
    final_text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop: str = ""  # end_turn | refusal | max_turns | max_tokens | error
    turns: int = 0
    seconds: float = 0.0
    usage: dict[str, int] = field(default_factory=dict)
    error: str | None = None
    prompt_version: str = PROMPT_VERSION

    def to_dict(self) -> dict:
        return asdict(self)


def execute(session: Session, name: str, args: Any, run: AgentRun) -> tuple[str, bool]:
    """Run one tool call; returns (content for the model, is_error) and records it."""
    if not isinstance(args, dict):
        args = {}
    call = ToolCall(name=name, input=args)
    run.tool_calls.append(call)
    try:
        call.result = session.dispatch(name, args)
        return json.dumps(call.result), False
    except ToolError as e:
        call.error = str(e)
        return f"Error: {e}", True


class AnthropicBackend:
    provider = "anthropic"

    def __init__(self, client=None, model: str | None = None, effort: str = "medium",
                 max_turns: int = MAX_TURNS) -> None:
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client
        self.model = model or os.environ.get("CHIPLET_SI_LLM_MODEL", DEFAULT_CLAUDE_MODEL)
        self.effort = effort
        self.max_turns = max_turns

    def _create(self, messages: list) -> Any:
        kwargs: dict[str, Any] = dict(
            model=self.model, max_tokens=16000, system=SYSTEM_PROMPT, tools=TOOLS,
            messages=messages, output_config={"effort": self.effort},
        )
        if self.model in _FALLBACK_MODELS:
            kwargs.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        return self.client.beta.messages.create(**kwargs)

    def run(self, question: str, session: Session, run: AgentRun) -> None:
        messages: list = [{"role": "user", "content": question}]
        for _ in range(self.max_turns):
            resp = self._create(messages)
            run.turns += 1
            u = getattr(resp, "usage", None)
            for k in ("input_tokens", "output_tokens"):
                run.usage[k] = run.usage.get(k, 0) + int(getattr(u, k, 0) or 0)
            text = "".join(b.text for b in resp.content if b.type == "text")
            if resp.stop_reason == "refusal":
                run.stop, run.final_text = "refusal", text
                return
            if resp.stop_reason == "max_tokens":
                run.stop, run.final_text = "max_tokens", text
                return
            messages.append({"role": "assistant", "content": resp.content})
            if resp.stop_reason == "pause_turn":
                continue
            uses = [b for b in resp.content if b.type == "tool_use"]
            if not uses:
                run.stop, run.final_text = "end_turn", text
                return
            results = []
            for b in uses:
                content, is_error = execute(session, b.name, b.input, run)
                results.append({"type": "tool_result", "tool_use_id": b.id,
                                "content": content, "is_error": is_error})
            messages.append({"role": "user", "content": results})  # all results, one turn
        run.stop = "max_turns"


class OllamaBackend:
    provider = "ollama"

    def __init__(self, model: str | None = None, host: str | None = None,
                 transport=None, timeout: float = 600.0, max_turns: int = MAX_TURNS) -> None:
        import httpx

        self.model = model or os.environ.get("CHIPLET_SI_OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.http = httpx.Client(transport=transport, timeout=timeout)
        self.max_turns = max_turns
        self.tools = [{"type": "function", "function": {
            "name": t["name"], "description": t["description"],
            "parameters": t["input_schema"]}} for t in TOOLS]

    def run(self, question: str, session: Session, run: AgentRun) -> None:
        messages: list = [{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": question}]
        for _ in range(self.max_turns):
            r = self.http.post(f"{self.host}/api/chat", json={
                "model": self.model, "messages": messages, "tools": self.tools,
                "stream": False, "options": {"temperature": 0, "num_ctx": 16384}})
            r.raise_for_status()
            body = r.json()
            run.turns += 1
            run.usage["input_tokens"] = run.usage.get("input_tokens", 0) + int(
                body.get("prompt_eval_count", 0) or 0)
            run.usage["output_tokens"] = run.usage.get("output_tokens", 0) + int(
                body.get("eval_count", 0) or 0)
            msg = body.get("message", {})
            messages.append(msg)
            calls = msg.get("tool_calls") or []
            if not calls:
                run.stop, run.final_text = "end_turn", msg.get("content", "")
                return
            for c in calls:
                fn = c.get("function", {})
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = None
                if args is None:
                    content, _ = f"Error: arguments for {fn.get('name')} are not valid JSON", True
                    run.tool_calls.append(ToolCall(fn.get("name", "?"), {}, error=content))
                else:
                    content, _ = execute(session, fn.get("name", ""), args, run)
                messages.append({"role": "tool", "content": content,
                                 "tool_name": fn.get("name", "")})
        run.stop = "max_turns"


Step = tuple[str, Callable[[list[ToolCall]], Any]]


class ScriptedBackend:
    """Replays ('tool', name, input_fn) / ('final', text_fn) steps; *_fn see prior calls."""

    provider = "scripted"
    model = "script"

    def __init__(self, steps: list[tuple]) -> None:
        self.steps = steps

    def run(self, question: str, session: Session, run: AgentRun) -> None:
        for step in self.steps:
            run.turns += 1
            if step[0] == "tool":
                _, name, input_fn = step
                execute(session, name, input_fn(run.tool_calls), run)
            elif step[0] == "final":
                run.stop, run.final_text = "end_turn", step[1](run.tool_calls)
                return
        run.stop = "max_turns"


def run_agent(question: str, backend, session: Session | None = None) -> AgentRun:
    session = session or Session()
    run = AgentRun(provider=backend.provider, model=backend.model, question=question)
    t0 = time.perf_counter()
    try:
        backend.run(question, session, run)
    except Exception as e:  # a failed run is recorded and scored as a failure, not hidden
        run.stop, run.error = "error", f"{type(e).__name__}: {e}"
    run.seconds = round(time.perf_counter() - t0, 2)
    return run


def make_backend(provider: str, model: str | None = None):
    if provider == "anthropic":
        return AnthropicBackend(model=model)
    if provider == "ollama":
        return OllamaBackend(model=model)
    raise ValueError(f"unknown provider {provider!r} (anthropic | ollama)")
