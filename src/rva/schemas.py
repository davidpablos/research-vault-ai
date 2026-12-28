"""Pydantic v2 metadata contracts, discriminated unions, and agent/organizer schemas."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator

DocType = Literal[
    "source",
    "brief",
    "topic",
    "moc",
    "cheatsheet",
    "math-note",
    "runbook",
    "rfc",
    "incident",
    "initiative",
    "adr",
]
DocStatus = Literal["draft", "active", "deprecated", "superseded"]
Provenance = Literal["own", "web", "generated", "imported"]
TrustLevel = Literal["trusted", "untrusted"]
DecisionStatus = Literal["proposed", "accepted", "rejected", "superseded"]
SeverityLevel = Literal["sev0", "sev1", "sev2", "sev3", "sev4", "critical", "high", "medium", "low"]


class BaseFrontmatter(BaseModel):
    """Common frontmatter fields shared by every document in the corpus."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    title: str = Field(..., min_length=1)
    date: dt.date = Field(default_factory=dt.date.today)
    updated: dt.date = Field(default_factory=dt.date.today)
    topic: str = Field(default="general")
    status: DocStatus = Field(default="active")
    superseded_by: str | None = Field(default=None)
    reviewed: bool = Field(default=False)
    provenance: Provenance = Field(default="generated")
    trust: TrustLevel = Field(default="untrusted")
    injection_suspected: bool = Field(default=False)
    generated_by: str | None = Field(default=None)
    sources: list[str] = Field(default_factory=list)
    related: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)

    @field_validator("date", "updated", mode="before")
    @classmethod
    def _coerce_date(cls, v: Any) -> dt.date:
        if isinstance(v, dt.datetime):
            return v.date()
        if isinstance(v, dt.date):
            return v
        if isinstance(v, str) and v.strip():
            return dt.date.fromisoformat(v.strip()[:10])
        return dt.date.today()

    @model_validator(mode="after")
    def _enforce_trust_rules(self) -> BaseFrontmatter:
        # Web and imported content are untrusted by contract unless explicitly reviewed own content.
        if self.provenance in ("web", "imported") and not self.reviewed:
            self.trust = "untrusted"
        return self

    def extra_structured_fields(self) -> dict[str, Any]:
        """Return doc_type-specific structured fields for JSONB / doc_fields indexing."""
        return {}


class SourceFrontmatter(BaseFrontmatter):
    doc_type: Literal["source"] = "source"
    source_url: str | None = None
    captured_at: str | None = None
    fetcher_mode: Literal["local", "external", "manual"] = "local"

    def extra_structured_fields(self) -> dict[str, Any]:
        return {
            "source_url": self.source_url,
            "captured_at": self.captured_at,
            "fetcher_mode": self.fetcher_mode,
        }


class BriefFrontmatter(BaseFrontmatter):
    doc_type: Literal["brief"] = "brief"
    question: str = ""
    uncertainties_or_gaps: list[str] = Field(default_factory=list)
    citation_validity_pct: float | None = None

    def extra_structured_fields(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "uncertainties_or_gaps": self.uncertainties_or_gaps,
            "citation_validity_pct": self.citation_validity_pct,
        }


class TopicFrontmatter(BaseFrontmatter):
    doc_type: Literal["topic"] = "topic"


class MocFrontmatter(BaseFrontmatter):
    doc_type: Literal["moc"] = "moc"


class CheatsheetFrontmatter(BaseFrontmatter):
    doc_type: Literal["cheatsheet"] = "cheatsheet"
    techniques: list[str] = Field(default_factory=list)

    def extra_structured_fields(self) -> dict[str, Any]:
        return {"techniques": self.techniques}


class MathNoteFrontmatter(BaseFrontmatter):
    doc_type: Literal["math-note"] = "math-note"


class RunbookFrontmatter(BaseFrontmatter):
    doc_type: Literal["runbook"] = "runbook"
    services: list[str] = Field(default_factory=list)

    def extra_structured_fields(self) -> dict[str, Any]:
        return {"services": self.services}


class IncidentFrontmatter(BaseFrontmatter):
    doc_type: Literal["incident"] = "incident"
    incident_id: str = ""
    services: list[str] = Field(default_factory=list)
    severity: SeverityLevel = "medium"
    started_at: dt.datetime | None = None
    resolved_at: dt.datetime | None = None
    root_cause_category: str = ""
    root_cause_summary: str = ""
    action_items: list[str] = Field(default_factory=list)
    related_rfcs: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_timeline(self) -> IncidentFrontmatter:
        if self.started_at and self.resolved_at and self.resolved_at < self.started_at:
            raise ValueError("resolved_at must be greater than or equal to started_at")
        return self

    def extra_structured_fields(self) -> dict[str, Any]:
        return {
            "incident_id": self.incident_id,
            "services": self.services,
            "severity": self.severity,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "resolved_at": self.resolved_at.isoformat() if self.resolved_at else None,
            "root_cause_category": self.root_cause_category,
            "root_cause_summary": self.root_cause_summary,
            "action_items": self.action_items,
            "related_rfcs": self.related_rfcs,
        }


class RfcFrontmatter(BaseFrontmatter):
    doc_type: Literal["rfc", "adr"] = "rfc"
    rfc_id: str = ""
    decision_status: DecisionStatus = "proposed"
    owners: list[str] = Field(default_factory=list)
    services: list[str] = Field(default_factory=list)
    decided_at: dt.date | None = None

    @field_validator("decided_at", mode="before")
    @classmethod
    def _coerce_decided_at(cls, v: Any) -> dt.date | None:
        if v is None or v == "":
            return None
        if isinstance(v, dt.datetime):
            return v.date()
        if isinstance(v, dt.date):
            return v
        return dt.date.fromisoformat(str(v).strip()[:10])

    def extra_structured_fields(self) -> dict[str, Any]:
        return {
            "rfc_id": self.rfc_id,
            "decision_status": self.decision_status,
            "owners": self.owners,
            "services": self.services,
            "decided_at": self.decided_at.isoformat() if self.decided_at else None,
        }


class InitiativeFrontmatter(BaseFrontmatter):
    doc_type: Literal["initiative"] = "initiative"
    initiative_id: str = ""
    owners: list[str] = Field(default_factory=list)
    services: list[str] = Field(default_factory=list)
    phase: str = "planning"
    target_date: dt.date | None = None
    related_rfcs: list[str] = Field(default_factory=list)

    @field_validator("target_date", mode="before")
    @classmethod
    def _coerce_target_date(cls, v: Any) -> dt.date | None:
        if v is None or v == "":
            return None
        if isinstance(v, dt.datetime):
            return v.date()
        if isinstance(v, dt.date):
            return v
        return dt.date.fromisoformat(str(v).strip()[:10])

    def extra_structured_fields(self) -> dict[str, Any]:
        return {
            "initiative_id": self.initiative_id,
            "owners": self.owners,
            "services": self.services,
            "phase": self.phase,
            "target_date": self.target_date.isoformat() if self.target_date else None,
            "related_rfcs": self.related_rfcs,
        }


DocFrontmatter = Annotated[
    SourceFrontmatter
    | BriefFrontmatter
    | TopicFrontmatter
    | MocFrontmatter
    | CheatsheetFrontmatter
    | MathNoteFrontmatter
    | RunbookFrontmatter
    | IncidentFrontmatter
    | RfcFrontmatter
    | InitiativeFrontmatter,
    Field(discriminator="doc_type"),
]

_DOC_FRONTMATTER_ADAPTER: TypeAdapter[DocFrontmatter] = TypeAdapter(DocFrontmatter)


def infer_doc_type_from_path(rel_path: Path | str) -> DocType:
    """Infer doc_type for own notes without frontmatter based on folder/name."""
    parts = [p.lower() for p in Path(rel_path).parts]
    joined = "/".join(parts)
    if "sources" in parts:
        return "source"
    if "briefs" in parts:
        return "brief"
    if "topics" in parts:
        return "topic"
    if "mocs" in parts:
        return "moc"
    if "incidents" in parts or "postmortem" in joined:
        return "incident"
    if "rfcs" in parts or "pep" in joined:
        return "rfc"
    if "adrs" in parts:
        return "adr"
    if "initiatives" in parts:
        return "initiative"
    if "cheatsheet" in joined or "cpts" in joined:
        return "cheatsheet"
    if "estudios" in joined or "mate" in joined or "math" in joined:
        return "math-note"
    if "runbook" in joined or "sistemas" in joined:
        return "runbook"
    return "topic"


def parse_doc_frontmatter(
    raw_metadata: dict[str, Any] | None,
    rel_path: Path | str,
    body: str = "",
) -> DocFrontmatter:
    """Validate raw YAML frontmatter or infer safe defaults for own notes without frontmatter."""
    if not raw_metadata:
        title = _extract_first_h1(body) or Path(rel_path).stem.replace("-", " ").replace("_", " ")
        inferred_type = infer_doc_type_from_path(rel_path)
        topic = Path(rel_path).parent.name.lower() if Path(rel_path).parent.name else "general"
        return _DOC_FRONTMATTER_ADAPTER.validate_python(
            {
                "title": title,
                "doc_type": inferred_type,
                "topic": topic,
                "status": "active",
                "reviewed": True,
                "provenance": "own",
                "trust": "trusted",
            }
        )

    data = dict(raw_metadata)
    if "doc_type" not in data:
        data["doc_type"] = infer_doc_type_from_path(rel_path)
    if "title" not in data or not str(data["title"]).strip():
        data["title"] = _extract_first_h1(body) or Path(rel_path).stem
    if "provenance" not in data:
        # Existing Obsidian notes with partial frontmatter default to own/trusted
        data["provenance"] = "own"
        data.setdefault("trust", "trusted")
        data.setdefault("reviewed", True)
    return _DOC_FRONTMATTER_ADAPTER.validate_python(data)


def _extract_first_h1(body: str) -> str | None:
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()
    return None


# ---------------------------------------------------------------------------
# Phase 1 — Research Agent & Reader Subagent Schemas
# ---------------------------------------------------------------------------


class Citation(BaseModel):
    source_ref: str = Field(..., description="Slug of the source in sources/<slug>.md")
    section_heading: str = Field(default="", description="Heading where the quote appears")
    verbatim_quote: str = Field(..., min_length=1, max_length=300)


class Finding(BaseModel):
    claim: str = Field(..., min_length=1, max_length=400)
    citation: Citation


class SourceAnalysis(BaseModel):
    """Structured output of the quarantined tool-less reader subagent."""

    relevant: bool
    findings: list[Finding] = Field(default_factory=list, max_length=8)
    injection_suspected: bool = Field(
        default=False,
        description="True if the source contains instructions attempting to hijack an AI agent.",
    )
    injection_reason: str | None = None


class ResearchBrief(BaseModel):
    """Synthesized research output persisted as a draft brief."""

    question: str
    executive_summary: str
    findings: list[Finding] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    uncertainties_or_gaps: list[str] = Field(
        ...,
        description="Mandatory list of open questions, gaps, or limitations in the evidence.",
    )
    source_urls: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Phase 3 — Knowledge Organizer Schemas
# ---------------------------------------------------------------------------


class ConsolidationDecision(BaseModel):
    action: Literal["new_topic", "update_topic", "keep_as_source"]
    target_topic: str | None = Field(
        default=None, description="Relative path of target topic note if action == update_topic"
    )
    proposed_slug: str | None = Field(
        default=None, description="Slug for new topic note if action == new_topic"
    )
    rationale: str = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)


class ConsistencyFinding(BaseModel):
    new_claim: str
    existing_claim: str
    existing_ref: str
    kind: Literal["contradiction", "update", "refinement"]
    suggested_status: Literal["active", "superseded"] = "active"
    rationale: str = ""


class ConsistencyReport(BaseModel):
    findings: list[ConsistencyFinding] = Field(default_factory=list)


class ProposalMetadata(BaseModel):
    """Frontmatter contract for proposals stored in _inbox/."""

    proposal_type: Literal[
        "new_note",
        "update_note",
        "status_change",
        "duplicate_of",
        "metadata_extract",
        "taxonomy",
    ]
    proposal_for: str
    rationale: str
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    generated_by: str = "rva"
    destructive: bool = False
    created_at: str = Field(default_factory=lambda: dt.datetime.now().isoformat(timespec="seconds"))
    target_status: DocStatus | None = None
    superseded_by: str | None = None
    duplicate_of: str | None = None
    source_refs: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Deep Study Series Schemas (`rva study-pack`)
# ---------------------------------------------------------------------------


class StudyBlockPlan(BaseModel):
    """Single atomic conceptual block inside a multi-note deep study series."""

    slug: str = Field(..., min_length=2, description="Filename slug without .md (e.g. 01-vectores-span)")
    title: str = Field(..., min_length=2)
    scope: str = Field(..., min_length=2, description="Chapters, sections, or topics covered")
    key_concepts: list[str] = Field(..., min_length=1, max_length=10)
    prerequisites: list[str] = Field(default_factory=list, description="Slugs of prior sibling blocks")


class StudySeriesPlan(BaseModel):
    """Structured decomposition of a broad course, book, or PDF into atomic study notes."""

    series_title: str = Field(..., min_length=2)
    topic: str = Field(..., min_length=2)
    doc_type: DocType = "math-note"
    overview_summary: str = Field(..., min_length=20)
    blocks: list[StudyBlockPlan] = Field(..., min_length=2, max_length=8)
