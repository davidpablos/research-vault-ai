"""Session 0.2 — Complete Phase 0 sandbox testing the raw Gemini API (`google-genai`).

Demonstrates:
1. Structured output validated strictly with Pydantic.
2. Manual tool-calling loop with automatic function calling disabled and path sandboxing.
3. Context caching (implicit >2048 tokens with fallback to explicit cache).
4. Stop reason (`MAX_TOKENS`), short timeout, and `APIError` handling with backoff.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

DEFAULT_MODEL = "gemini-2.5-flash"


class ConceptSummary(BaseModel):
    """Pydantic schema for test 1 (structured output)."""

    title: str = Field(..., description="Short title of the technical concept")
    summary: str = Field(..., description="Two-sentence technical summary")
    key_points: list[str] = Field(..., min_length=1, max_length=6)
    commands: list[str] = Field(default_factory=list, description="Relevant CLI commands, if any")


class GeminiSandbox:
    """Groups the 4 manual Phase 0 tests using google-genai."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        allowed_dir: Path | None = None,
        client: genai.Client | None = None,
    ) -> None:
        self.model = model
        self.allowed_dir = (allowed_dir or Path.cwd()).resolve()
        self.client = client or genai.Client()  # reads GEMINI_API_KEY from env

    def _print_usage(self, label: str, response: types.GenerateContentResponse) -> dict[str, int]:
        """Print and return the token breakdown from response.usage_metadata."""
        usage = getattr(response, "usage_metadata", None)
        stats = {
            "prompt_token_count": int(getattr(usage, "prompt_token_count", 0) or 0),
            "candidates_token_count": int(getattr(usage, "candidates_token_count", 0) or 0),
            "cached_content_token_count": int(
                getattr(usage, "cached_content_token_count", 0) or 0
            ),
            "total_token_count": int(getattr(usage, "total_token_count", 0) or 0),
        }
        print(
            f"[{label}] in={stats['prompt_token_count']} "
            f"out={stats['candidates_token_count']} "
            f"cached={stats['cached_content_token_count']} "
            f"total={stats['total_token_count']}"
        )
        return stats

    def _read_local_markdown(self, filename: str) -> str:
        """Read a local .md file restricted strictly to self.allowed_dir."""
        candidate = (self.allowed_dir / filename).resolve()
        if not candidate.is_relative_to(self.allowed_dir):
            return f"ERROR: path traversal blocked for {filename!r}"
        if candidate.suffix.lower() != ".md":
            return f"ERROR: only .md files are allowed (got {candidate.suffix!r})"
        if not candidate.is_file():
            return f"ERROR: file not found: {filename!r}"
        return candidate.read_text(encoding="utf-8")[:8000]

    def test_structured_output(self, text: str) -> ConceptSummary:
        """Test 1: structured output validated strictly with Pydantic."""
        response = self.client.models.generate_content(
            model=self.model,
            contents=f"Extract a structured technical summary from this text:\n\n{text}",
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=ConceptSummary,
            ),
        )
        self._print_usage("structured_output", response)
        parsed = ConceptSummary.model_validate_json(response.text or "{}")
        print(parsed.model_dump_json(indent=2))
        return parsed

    def test_manual_tool_calling(self, prompt: str) -> str:
        """Test 2: manual tool calling loop with automatic execution disabled."""

        def read_local_markdown(filename: str) -> str:
            """Read a local Markdown (.md) file inside the sandbox directory."""
            return self._read_local_markdown(filename)

        config = types.GenerateContentConfig(
            temperature=0.0,
            tools=[read_local_markdown],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        history: list[Any] = [
            types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
        ]

        for step in range(1, 5):
            response = self.client.models.generate_content(
                model=self.model,
                contents=history,
                config=config,
            )
            self._print_usage(f"tool_loop_step_{step}", response)
            if not response.function_calls:
                final_text = response.text or ""
                print(f"Final answer:\n{final_text}")
                return final_text

            model_content = response.candidates[0].content
            history.append(model_content)
            response_parts: list[types.Part] = []
            for call in response.function_calls:
                print(f" -> Tool requested: {call.name}({dict(call.args or {})})")
                if call.name == "read_local_markdown":
                    result_text = read_local_markdown(str((call.args or {}).get("filename", "")))
                else:
                    result_text = f"ERROR: unknown tool {call.name}"
                response_parts.append(
                    types.Part.from_function_response(
                        name=call.name,
                        response={"content": result_text},
                    )
                )
            history.append(types.Content(role="user", parts=response_parts))

        return "Stopped after max manual tool steps."

    def test_context_caching(self, long_prefix: str, q1: str, q2: str) -> dict[str, int]:
        """Test 3: implicit caching (>2048 tokens) with explicit cache fallback."""
        r1 = self.client.models.generate_content(
            model=self.model,
            contents=f"{long_prefix}\n\nQuestion: {q1}",
            config=types.GenerateContentConfig(temperature=0.0),
        )
        self._print_usage("cache_implicit_call_1", r1)

        r2 = self.client.models.generate_content(
            model=self.model,
            contents=f"{long_prefix}\n\nQuestion: {q2}",
            config=types.GenerateContentConfig(temperature=0.0),
        )
        stats2 = self._print_usage("cache_implicit_call_2", r2)
        if stats2["cached_content_token_count"] > 0:
            return stats2

        print("Implicit cache returned 0 cached tokens; trying explicit cache...")
        cache = self.client.caches.create(
            model=self.model,
            config=types.CreateCachedContentConfig(
                contents=[long_prefix],
                ttl="120s",
            ),
        )
        try:
            r3 = self.client.models.generate_content(
                model=self.model,
                contents=f"Question: {q2}",
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    cached_content=cache.name,
                ),
            )
            return self._print_usage("cache_explicit_call", r3)
        finally:
            if cache.name:
                self.client.caches.delete(name=cache.name)

    def test_stop_reason_and_errors(self, prompt: str) -> None:
        """Test 4: finish_reason=MAX_TOKENS, short timeout, and APIError retry handling."""
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(max_output_tokens=30, temperature=0.0),
        )
        self._print_usage("max_tokens_test", response)
        finish_reason = (
            response.candidates[0].finish_reason if response.candidates else None
        )
        print(f"finish_reason={finish_reason}")

        short_client = genai.Client(http_options=types.HttpOptions(timeout=1))
        for attempt in range(1, 3):
            try:
                short_client.models.generate_content(
                    model=self.model,
                    contents="Say ok.",
                )
                break
            except (errors.APIError, TimeoutError, Exception) as exc:
                print(f"Controlled failure on attempt {attempt}: {type(exc).__name__}: {exc}")
                time.sleep(0.1 * attempt)

    def run_all(self) -> None:
        """Run all 4 Phase 0 experiments in order."""
        print("=== 1. Structured output ===")
        self.test_structured_output(
            "Btrfs is a copy-on-write filesystem for Linux supporting transparent zstd "
            "compression (`mount -o compress=zstd:3`), snapshots (`btrfs subvolume snapshot`), "
            "and online scrubbing (`btrfs scrub start /`)."
        )

        print("\n=== 2. Manual tool calling ===")
        self.test_manual_tool_calling(
            "Read README.md using your tool and summarize the 4 architectural planes in 4 bullets."
        )

        print("\n=== 3. Context caching ===")
        long_prefix = (
            "Technical reference corpus for caching verification.\n"
            + ("Btrfs copy-on-write subvolumes, checksums, and zstd compression details. " * 260)
        )
        self.test_context_caching(
            long_prefix=long_prefix,
            q1="What filesystem is discussed in the reference?",
            q2="Which compression algorithm is mentioned?",
        )

        print("\n=== 4. Stop reason & errors ===")
        self.test_stop_reason_and_errors(
            "Explain the full mathematical proof of the spectral theorem in exhaustive detail."
        )


def main() -> None:
    load_dotenv()
    sandbox = GeminiSandbox()
    sandbox.run_all()


if __name__ == "__main__":
    main()
