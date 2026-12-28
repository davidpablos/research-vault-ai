"""Observability from Day 1: OpenTelemetry GenAI-aligned JSONL tracing."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rva.config import DEFAULT_PRICING, ModelPricing, estimate_cost_eur


@dataclass
class TraceEvent:
    """Single LLM or tool call event aligned with OpenTelemetry GenAI semantic conventions."""

    run_id: str
    step: int
    mode: str
    component: str
    model: str = ""
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    tool_name: str | None = None
    status: str = "ok"
    estimated_cost_eur: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunSummary:
    run_id: str
    mode: str
    steps: int
    total_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int
    total_cache_read_tokens: int
    cache_hit_pct: float
    total_cost_eur: float
    trace_file: Path | None = None

    def format_line(self) -> str:
        return (
            f"run={self.run_id} mode={self.mode} steps={self.steps} "
            f"latency={self.total_latency_ms:.0f}ms "
            f"tokens(in={self.total_input_tokens}, out={self.total_output_tokens}, "
            f"cache_hit={self.cache_hit_pct:.1f}%) "
            f"cost=€{self.total_cost_eur:.5f}"
        )


class Tracer:
    """Appends structured TraceEvents to traces/<YYYYMMDD_HHMMSS>_<run_id>.jsonl."""

    def __init__(
        self,
        traces_dir: Path | None = None,
        mode: str = "workflow",
        run_id: str | None = None,
        pricing: dict[str, ModelPricing] | None = None,
        persist: bool = True,
    ) -> None:
        self.run_id = run_id or uuid.uuid4().hex[:8]
        self.mode = mode
        self.pricing = pricing or DEFAULT_PRICING
        self.events: list[TraceEvent] = []
        self._step = 0
        self.trace_file: Path | None = None

        if persist and traces_dir is not None:
            traces_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
            self.trace_file = traces_dir / f"{ts}_{self.run_id}.jsonl"

    def record(
        self,
        component: str,
        *,
        model: str = "",
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
        latency_ms: float = 0.0,
        tool_name: str | None = None,
        status: str = "ok",
        extra: dict[str, Any] | None = None,
    ) -> TraceEvent:
        self._step += 1
        cost = (
            estimate_cost_eur(
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cache_read_tokens=cache_read_tokens,
                cache_write_tokens=cache_write_tokens,
                pricing_table=self.pricing,
            )
            if model
            else 0.0
        )
        event = TraceEvent(
            run_id=self.run_id,
            step=self._step,
            mode=self.mode,
            component=component,
            model=model,
            input_tokens=input_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
            output_tokens=output_tokens,
            latency_ms=round(latency_ms, 2),
            tool_name=tool_name,
            status=status,
            estimated_cost_eur=cost,
            extra=extra or {},
        )
        self.events.append(event)
        if self.trace_file is not None:
            with self.trace_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(event), ensure_ascii=False) + "\n")
        return event

    @property
    def total_cost_eur(self) -> float:
        return round(sum(e.estimated_cost_eur for e in self.events), 6)

    def summarize(self) -> RunSummary:
        total_in = sum(e.input_tokens for e in self.events)
        total_out = sum(e.output_tokens for e in self.events)
        total_cache_read = sum(e.cache_read_tokens for e in self.events)
        cache_pct = (total_cache_read / total_in * 100.0) if total_in > 0 else 0.0
        return RunSummary(
            run_id=self.run_id,
            mode=self.mode,
            steps=len(self.events),
            total_latency_ms=round(sum(e.latency_ms for e in self.events), 2),
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            total_cache_read_tokens=total_cache_read,
            cache_hit_pct=round(cache_pct, 2),
            total_cost_eur=self.total_cost_eur,
            trace_file=self.trace_file,
        )
