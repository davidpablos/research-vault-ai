"""Minimal raw LLM client (google-genai primary + OpenAI-compatible/Ollama adapter for F4.7).

Zero magic agent frameworks: exposes explicit text, structured-output, and manual tool-calling
methods with exponential backoff + jitter and OpenTelemetry-aligned tracing hooks.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

import httpx
from pydantic import BaseModel

from rva.config import LLMConfig
from rva.telemetry import Tracer

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class ToolSpec:
    """Provider-neutral tool declaration (JSON Schema)."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    """Single tool invocation requested by the LLM (never auto-executed)."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response from a raw LLM turn."""

    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    model: str = ""
    raw_content: Any = None


class LLMClient(Protocol):
    """Minimal protocol implemented by GeminiClient, OpenAICompatClient, and test fakes."""

    def generate_text(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        model: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 2048,
        component: str = "llm",
    ) -> LLMResponse: ...

    def generate_structured(
        self,
        *,
        system: str,
        prompt: str,
        schema: type[T],
        model: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 2048,
        component: str = "llm_structured",
    ) -> tuple[T, LLMResponse]: ...

    def generate_with_tools(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec],
        model: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 2048,
        component: str = "llm_tools",
    ) -> LLMResponse: ...


def _retry_with_backoff(fn, max_retries: int = 3, base_delay: float = 0.5):
    """Exponential backoff with jitter for transient 429/5xx/network failures."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            retriable = any(
                code in msg
                for code in ("429", "500", "502", "503", "504", "529", "timeout", "overloaded")
            ) or isinstance(exc, (TimeoutError, httpx.TimeoutException, httpx.NetworkError))
            if not retriable or attempt == max_retries:
                raise
            delay = base_delay * (2**attempt) + random.uniform(0.0, 0.25)
            time.sleep(delay)
    assert last_exc is not None
    raise last_exc


class GeminiClient:
    """Thin wrapper over `google-genai` SDK with retries and telemetry."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        tracer: Tracer | None = None,
        api_key: str | None = None,
    ) -> None:
        from google import genai
        from google.genai import types

        self.config = config or LLMConfig()
        self.tracer = tracer
        self._types = types
        http_opts = types.HttpOptions(timeout=int(self.config.timeout_s * 1000))
        self._client = (
            genai.Client(api_key=api_key, http_options=http_opts)
            if api_key
            else genai.Client(http_options=http_opts)
        )

    def _to_gemini_contents(self, messages: list[dict[str, Any]]) -> list[Any]:
        types = self._types
        contents: list[Any] = []
        for msg in messages:
            role = msg["role"]
            if role == "assistant" and msg.get("raw_content") is not None:
                contents.append(msg["raw_content"])
                continue
            if role == "tool":
                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_function_response(
                                name=msg["name"],
                                response={"result": msg["content"]},
                            )
                        ],
                    )
                )
                continue
            g_role = "model" if role == "assistant" else "user"
            parts: list[Any] = []
            if msg.get("content"):
                parts.append(types.Part.from_text(text=str(msg["content"])))
            for tc in msg.get("tool_calls", []):
                parts.append(
                    types.Part.from_function_call(name=tc["name"], args=tc.get("arguments", {}))
                )
            contents.append(types.Content(role=g_role, parts=parts))
        return contents

    def _extract_usage(self, response: Any) -> tuple[int, int, int]:
        usage = getattr(response, "usage_metadata", None)
        in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        cached = int(getattr(usage, "cached_content_token_count", 0) or 0)
        return in_tok, out_tok, cached

    def _record(
        self,
        component: str,
        model: str,
        in_tok: int,
        out_tok: int,
        cached: int,
        latency_ms: float,
        status: str = "ok",
    ) -> None:
        if self.tracer is not None:
            self.tracer.record(
                component=component,
                model=model,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cache_read_tokens=cached,
                latency_ms=latency_ms,
                status=status,
            )

    def generate_text(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        model: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 2048,
        component: str = "llm",
    ) -> LLMResponse:
        target_model = model or self.config.fast_model
        types = self._types
        t0 = time.perf_counter()
        response = _retry_with_backoff(
            lambda: self._client.models.generate_content(
                model=target_model,
                contents=self._to_gemini_contents(messages),
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                ),
            ),
            max_retries=self.config.max_retries,
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        in_tok, out_tok, cached = self._extract_usage(response)
        self._record(component, target_model, in_tok, out_tok, cached, latency_ms)
        finish = (
            str(response.candidates[0].finish_reason) if getattr(response, "candidates", None) else "stop"
        )
        return LLMResponse(
            text=response.text or "",
            finish_reason=finish,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cache_read_tokens=cached,
            model=target_model,
            raw_content=response.candidates[0].content if response.candidates else None,
        )

    def generate_structured(
        self,
        *,
        system: str,
        prompt: str,
        schema: type[T],
        model: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 2048,
        component: str = "llm_structured",
    ) -> tuple[T, LLMResponse]:
        target_model = model or self.config.fast_model
        types = self._types
        t0 = time.perf_counter()
        response = _retry_with_backoff(
            lambda: self._client.models.generate_content(
                model=target_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    response_mime_type="application/json",
                    response_schema=schema,
                ),
            ),
            max_retries=self.config.max_retries,
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        in_tok, out_tok, cached = self._extract_usage(response)
        self._record(component, target_model, in_tok, out_tok, cached, latency_ms)
        parsed = schema.model_validate_json(response.text or "{}")
        llm_resp = LLMResponse(
            text=response.text or "",
            input_tokens=in_tok,
            output_tokens=out_tok,
            cache_read_tokens=cached,
            model=target_model,
        )
        return parsed, llm_resp

    def generate_with_tools(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec],
        model: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 2048,
        component: str = "llm_tools",
    ) -> LLMResponse:
        target_model = model or self.config.fast_model
        types = self._types
        declarations = [
            types.FunctionDeclaration(
                name=t.name,
                description=t.description,
                parameters_json_schema=t.parameters,
            )
            for t in tools
        ]
        tool_objs = [types.Tool(function_declarations=declarations)] if declarations else None

        t0 = time.perf_counter()
        response = _retry_with_backoff(
            lambda: self._client.models.generate_content(
                model=target_model,
                contents=self._to_gemini_contents(messages),
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    tools=tool_objs,
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                ),
            ),
            max_retries=self.config.max_retries,
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        in_tok, out_tok, cached = self._extract_usage(response)
        self._record(component, target_model, in_tok, out_tok, cached, latency_ms)

        calls: list[ToolCall] = []
        for idx, fc in enumerate(getattr(response, "function_calls", None) or []):
            calls.append(
                ToolCall(
                    id=getattr(fc, "id", None) or f"call_{idx}_{fc.name}",
                    name=fc.name,
                    arguments=dict(fc.args or {}),
                )
            )
        finish = (
            "tool_use"
            if calls
            else (
                str(response.candidates[0].finish_reason)
                if getattr(response, "candidates", None)
                else "stop"
            )
        )
        text = ""
        if getattr(response, "candidates", None) and response.candidates[0].content:
            text_parts = [
                p.text for p in (response.candidates[0].content.parts or []) if getattr(p, "text", None)
            ]
            text = "\n".join(text_parts)

        return LLMResponse(
            text=text,
            tool_calls=calls,
            finish_reason=finish,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cache_read_tokens=cached,
            model=target_model,
            raw_content=response.candidates[0].content if response.candidates else None,
        )


class OpenAICompatClient:
    """Second LLM adapter for Ollama or any OpenAI-compatible corporate endpoint (Module 4.7)."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        self.config = config or LLMConfig(provider="openai_compat")
        self.tracer = tracer
        self._base_url = self.config.openai_base_url.rstrip("/")

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.config.openai_api_key}",
            "Content-Type": "application/json",
        }

        def _do():
            with httpx.Client(timeout=self.config.timeout_s) as client:
                resp = client.post(f"{self._base_url}/chat/completions", json=payload, headers=headers)
                resp.raise_for_status()
                return resp.json()

        return _retry_with_backoff(_do, max_retries=self.config.max_retries)

    def _to_messages(self, system: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "tool":
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": m.get("tool_call_id", m.get("name", "call")),
                        "content": str(m["content"]),
                    }
                )
            elif m["role"] == "assistant" and m.get("tool_calls"):
                out.append(
                    {
                        "role": "assistant",
                        "content": m.get("content") or "",
                        "tool_calls": [
                            {
                                "id": tc["id"],
                                "type": "function",
                                "function": {
                                    "name": tc["name"],
                                    "arguments": json.dumps(tc.get("arguments", {})),
                                },
                            }
                            for tc in m["tool_calls"]
                        ],
                    }
                )
            else:
                out.append({"role": m["role"], "content": str(m.get("content", ""))})
        return out

    def generate_text(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        model: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 2048,
        component: str = "llm",
    ) -> LLMResponse:
        target_model = model or self.config.fast_model
        t0 = time.perf_counter()
        data = self._post(
            {
                "model": target_model,
                "messages": self._to_messages(system, messages),
                "temperature": temperature,
                "max_tokens": max_output_tokens,
            }
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        choice = data["choices"][0]
        usage = data.get("usage", {})
        in_tok = int(usage.get("prompt_tokens", 0))
        out_tok = int(usage.get("completion_tokens", 0))
        if self.tracer:
            self.tracer.record(
                component=component,
                model=target_model,
                input_tokens=in_tok,
                output_tokens=out_tok,
                latency_ms=latency_ms,
            )
        return LLMResponse(
            text=choice["message"].get("content") or "",
            finish_reason=choice.get("finish_reason", "stop"),
            input_tokens=in_tok,
            output_tokens=out_tok,
            model=target_model,
        )

    def generate_structured(
        self,
        *,
        system: str,
        prompt: str,
        schema: type[T],
        model: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 2048,
        component: str = "llm_structured",
    ) -> tuple[T, LLMResponse]:
        schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        strict_system = (
            f"{system}\n\nRespond ONLY with valid JSON matching this JSON Schema:\n{schema_json}"
        )
        resp = self.generate_text(
            system=strict_system,
            messages=[{"role": "user", "content": prompt}],
            model=model,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            component=component,
        )
        text = resp.text.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            text = "\n".join(lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:])
        return schema.model_validate_json(text), resp

    def generate_with_tools(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec],
        model: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 2048,
        component: str = "llm_tools",
    ) -> LLMResponse:
        target_model = model or self.config.fast_model
        t0 = time.perf_counter()
        payload: dict[str, Any] = {
            "model": target_model,
            "messages": self._to_messages(system, messages),
            "temperature": temperature,
            "max_tokens": max_output_tokens,
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]
        data = self._post(payload)
        latency_ms = (time.perf_counter() - t0) * 1000
        choice = data["choices"][0]
        msg = choice["message"]
        usage = data.get("usage", {})
        in_tok = int(usage.get("prompt_tokens", 0))
        out_tok = int(usage.get("completion_tokens", 0))
        if self.tracer:
            self.tracer.record(
                component=component,
                model=target_model,
                input_tokens=in_tok,
                output_tokens=out_tok,
                latency_ms=latency_ms,
            )
        calls: list[ToolCall] = []
        for tc in msg.get("tool_calls") or []:
            raw_args = tc["function"].get("arguments", "{}")
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            calls.append(ToolCall(id=tc["id"], name=tc["function"]["name"], arguments=args))
        return LLMResponse(
            text=msg.get("content") or "",
            tool_calls=calls,
            finish_reason="tool_use" if calls else choice.get("finish_reason", "stop"),
            input_tokens=in_tok,
            output_tokens=out_tok,
            model=target_model,
        )


def build_llm_client(config: LLMConfig, tracer: Tracer | None = None) -> LLMClient:
    """Factory returning the configured provider without leaking SDK details to callers."""
    if config.provider == "openai_compat":
        return OpenAICompatClient(config=config, tracer=tracer)
    return GeminiClient(config=config, tracer=tracer)
