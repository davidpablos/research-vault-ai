"""Tests for Phase 0 (sandbox, telemetry, config) and Pydantic discriminated-union schemas."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from rva.config import estimate_cost_eur, load_config
from rva.schemas import (
    BriefFrontmatter,
    IncidentFrontmatter,
    RfcFrontmatter,
    parse_doc_frontmatter,
)
from rva.telemetry import Tracer
from sandbox import GeminiSandbox


def test_sandbox_read_local_markdown_blocks_traversal(tmp_path: Path) -> None:
    (tmp_path / "allowed.md").write_text("# Hello\nWorld", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("top secret", encoding="utf-8")

    sb = GeminiSandbox.__new__(GeminiSandbox)
    sb.allowed_dir = tmp_path.resolve()

    assert "# Hello" in sb._read_local_markdown("allowed.md")
    assert "blocked" in sb._read_local_markdown("../../etc/passwd").lower()
    assert "only .md" in sb._read_local_markdown("secret.txt").lower()
    assert "not found" in sb._read_local_markdown("missing.md").lower()


def test_discriminated_union_frontmatter_and_defaults() -> None:
    # Own note without frontmatter -> infers own/trusted/reviewed=True
    fm = parse_doc_frontmatter(None, "01-Sistemas/btrfs-guide.md", "# Guía Btrfs\nContenido")
    assert fm.title == "Guía Btrfs"
    assert fm.doc_type == "runbook"
    assert fm.provenance == "own"
    assert fm.trust == "trusted"
    assert fm.reviewed is True

    # Brief frontmatter
    brief = parse_doc_frontmatter(
        {
            "title": "Test Brief",
            "doc_type": "brief",
            "status": "draft",
            "provenance": "generated",
            "question": "What is pgvector?",
            "uncertainties_or_gaps": ["Need benchmark at 1M vectors"],
        },
        "briefs/pgvector.md",
    )
    assert isinstance(brief, BriefFrontmatter)
    assert brief.extra_structured_fields()["question"] == "What is pgvector?"

    # RFC frontmatter
    rfc = parse_doc_frontmatter(
        {
            "title": "RFC-001",
            "doc_type": "rfc",
            "rfc_id": "RFC-001",
            "decision_status": "accepted",
            "services": ["svc-pricing-api"],
        },
        "records/rfcs/rfc-001.md",
    )
    assert isinstance(rfc, RfcFrontmatter)
    assert rfc.decision_status == "accepted"


def test_incident_timeline_validation_and_untrusted_web_enforcement() -> None:
    with pytest.raises(ValidationError, match="resolved_at"):
        IncidentFrontmatter(
            title="Bad timeline",
            started_at=datetime.fromisoformat("2026-12-10T12:00:00+00:00"),
            resolved_at=datetime.fromisoformat("2026-12-10T11:00:00+00:00"),
        )

    # Unreviewed web provenance is forced to untrusted even if caller asks for trusted
    src = parse_doc_frontmatter(
        {
            "title": "Web Page",
            "doc_type": "source",
            "provenance": "web",
            "trust": "trusted",
            "reviewed": False,
        },
        "sources/page.md",
    )
    assert src.trust == "untrusted"


def test_telemetry_tracer_and_cost_calculation(tmp_path: Path) -> None:
    tracer = Tracer(traces_dir=tmp_path, mode="workflow", run_id="test123")
    tracer.record(
        component="reader",
        model="gemini-2.5-flash",
        input_tokens=10_000,
        cache_read_tokens=6_000,
        output_tokens=1_000,
        latency_ms=250.0,
    )
    summary = tracer.summarize()
    assert summary.steps == 1
    assert summary.cache_hit_pct == 60.0
    assert summary.total_cost_eur > 0
    assert summary.trace_file is not None and summary.trace_file.is_file()
    assert estimate_cost_eur("local", 10_000, 1_000) == 0.0


def test_config_loads_example_toml(tmp_path: Path) -> None:
    cfg_file = tmp_path / "corpora.toml"
    cfg_file.write_text(
        '[defaults]\ndatabase_url = "postgresql://u:p@127.0.0.1:5432/db"\n\n'
        '[corpus.demo]\nwrite_root = "./w"\nread_roots = ["./r"]\nstate_dir = "./state"\n',
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    profile = cfg.get_corpus("demo")
    assert profile.database_url.startswith("postgresql://")
    assert profile.write_root == (tmp_path / "w").resolve()
