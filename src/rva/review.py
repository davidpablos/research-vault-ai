"""Human-in-the-loop proposal review CLI & engine (`review.py`).

Every decision is logged to `<write_root>/_inbox/_log.jsonl` so rejections feed back into
organization evals and acceptance rate without edits becomes a live production metric.
"""

from __future__ import annotations

import difflib
import json
import os
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import frontmatter
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax

from rva.config import CorpusProfile
from rva.fetcher import SSRFError

PROPOSAL_ONLY_KEYS = frozenset(
    {
        "proposal_type",
        "proposal_for",
        "rationale",
        "confidence",
        "destructive",
        "created_at",
        "target_status",
        "duplicate_of",
        "source_refs",
    }
)


@dataclass
class PendingProposal:
    inbox_path: Path
    proposal_type: str
    proposal_for: str
    rationale: str
    destructive: bool
    metadata: dict[str, Any]
    body: str


def list_pending_proposals(corpus: CorpusProfile) -> list[PendingProposal]:
    inbox = corpus.write_root / "_inbox"
    if not inbox.is_dir():
        return []
    proposals: list[PendingProposal] = []
    for md in sorted(inbox.glob("*.md")):
        post = frontmatter.load(md)
        meta = dict(post.metadata)
        proposals.append(
            PendingProposal(
                inbox_path=md,
                proposal_type=str(meta.get("proposal_type", "new_note")),
                proposal_for=str(meta.get("proposal_for", f"topics/{md.name}")),
                rationale=str(meta.get("rationale", "")),
                destructive=bool(meta.get("destructive", False)),
                metadata=meta,
                body=post.content,
            )
        )
    return proposals


def _resolve_write_target(corpus: CorpusProfile, rel_path: str) -> Path:
    root = corpus.write_root.resolve()
    target = (root / rel_path).resolve()
    if not target.is_relative_to(root):
        raise SSRFError(f"Proposal target escapes write_root: {rel_path!r}")
    return target


def render_proposal_diff(corpus: CorpusProfile, proposal: PendingProposal) -> str:
    """Produce unified diff between existing note (if any) and proposed body."""
    target = _resolve_write_target(corpus, proposal.proposal_for)
    old_lines = (
        frontmatter.load(target).content.splitlines(keepends=True)
        if target.is_file()
        else []
    )
    new_lines = proposal.body.splitlines(keepends=True)
    diff = difflib.unified_diff(
        old_lines,
        new_lines,
        fromfile=f"a/{proposal.proposal_for}",
        tofile=f"b/{proposal.proposal_for}",
    )
    return "".join(diff)


def _append_log(corpus: CorpusProfile, entry: dict[str, Any]) -> None:
    log_path = corpus.write_root / "_inbox" / "_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def apply_proposal(
    corpus: CorpusProfile,
    proposal: PendingProposal,
    *,
    edited: bool = False,
    promote_sources: bool = False,
) -> Path:
    """Approve and apply a proposal: sets `reviewed: true`, updates `updated`, logs decision."""
    target = _resolve_write_target(corpus, proposal.proposal_for)
    target.parent.mkdir(parents=True, exist_ok=True)
    today = datetime.now(UTC).date().isoformat()

    if proposal.proposal_type in ("status_change", "duplicate_of"):
        if not target.is_file():
            raise FileNotFoundError(f"Cannot change status of missing file: {target}")
        post = frontmatter.load(target)
        new_status = proposal.metadata.get("target_status") or (
            "deprecated" if proposal.proposal_type == "duplicate_of" else "superseded"
        )
        post.metadata["status"] = new_status
        if proposal.metadata.get("superseded_by"):
            post.metadata["superseded_by"] = proposal.metadata["superseded_by"]
        if proposal.metadata.get("duplicate_of"):
            post.metadata["duplicate_of"] = proposal.metadata["duplicate_of"]
        post.metadata["reviewed"] = True
        post.metadata["updated"] = today
        target.write_text(frontmatter.dumps(post) + "\n", encoding="utf-8")
    else:
        existing_meta = dict(frontmatter.load(target).metadata) if target.is_file() else {}
        clean_meta = {
            k: v for k, v in proposal.metadata.items() if k not in PROPOSAL_ONLY_KEYS
        }
        merged = {**existing_meta, **clean_meta}
        merged.setdefault("title", target.stem.replace("-", " ").title())
        merged.setdefault("date", today)
        merged["updated"] = today
        merged["status"] = "active"
        merged["reviewed"] = True

        body = proposal.body.rstrip()
        history_line = f"- {today} · Revisado y aprobado ({proposal.proposal_type})"
        if "## Historial" in body:
            body = f"{body}\n{history_line}\n"
        else:
            body = f"{body}\n\n## Historial\n{history_line}\n"

        post = frontmatter.Post(body, **merged)
        target.write_text(frontmatter.dumps(post) + "\n", encoding="utf-8")

    # Optionally promote cited draft sources in one step
    promoted: list[str] = []
    if promote_sources:
        for src_ref in proposal.metadata.get("source_refs") or []:
            src_path = _resolve_write_target(corpus, str(src_ref))
            if src_path.is_file():
                s_post = frontmatter.load(src_path)
                if not s_post.metadata.get("injection_suspected", False):
                    s_post.metadata["status"] = "active"
                    s_post.metadata["reviewed"] = True
                    s_post.metadata["updated"] = today
                    src_path.write_text(frontmatter.dumps(s_post) + "\n", encoding="utf-8")
                    promoted.append(str(src_ref))

    proposal.inbox_path.unlink(missing_ok=True)
    _append_log(
        corpus,
        {
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "decision": "accepted_edited" if edited else "accepted",
            "proposal_type": proposal.proposal_type,
            "proposal_for": proposal.proposal_for,
            "destructive": proposal.destructive,
            "promoted_sources": promoted,
        },
    )
    return target


def reject_proposal(
    corpus: CorpusProfile,
    proposal: PendingProposal,
    *,
    reason: str = "",
) -> None:
    """Reject a proposal, removing it from `_inbox/` and recording a negative eval sample."""
    proposal.inbox_path.unlink(missing_ok=True)
    _append_log(
        corpus,
        {
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "decision": "rejected",
            "proposal_type": proposal.proposal_type,
            "proposal_for": proposal.proposal_for,
            "destructive": proposal.destructive,
            "reason": reason,
        },
    )


def acceptance_rate_from_log(corpus: CorpusProfile) -> dict[str, float | int]:
    """Compute live production review metrics from `_inbox/_log.jsonl`."""
    log_path = corpus.write_root / "_inbox" / "_log.jsonl"
    if not log_path.is_file():
        return {"total": 0, "accepted": 0, "accepted_edited": 0, "rejected": 0, "clean_acceptance_rate": 0.0}
    entries = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    total = len(entries)
    acc = sum(1 for e in entries if e.get("decision") == "accepted")
    acc_ed = sum(1 for e in entries if e.get("decision") == "accepted_edited")
    rej = sum(1 for e in entries if e.get("decision") == "rejected")
    rate = round((acc / total) * 100.0, 2) if total else 0.0
    return {
        "total": total,
        "accepted": acc,
        "accepted_edited": acc_ed,
        "rejected": rej,
        "clean_acceptance_rate": rate,
    }


def interactive_review(corpus: CorpusProfile, console: Console | None = None) -> None:
    """Interactive terminal review loop: [a]ccept / [e]dit / [r]eject / [s]kip."""
    con = console or Console()
    proposals = list_pending_proposals(corpus)
    if not proposals:
        con.print(f"[green]No pending proposals in {corpus.write_root / '_inbox'}.[/green]")
        return

    for idx, prop in enumerate(proposals, start=1):
        warning = " [bold red][DESTRUCTIVE >20% DELETION][/bold red]" if prop.destructive else ""
        con.print(
            Panel(
                f"[bold]{prop.proposal_type}[/bold] -> `{prop.proposal_for}`{warning}\n"
                f"Rationale: {prop.rationale}",
                title=f"Proposal {idx}/{len(proposals)}: {prop.inbox_path.name}",
            )
        )
        diff_text = render_proposal_diff(corpus, prop)
        if diff_text:
            con.print(Syntax(diff_text, "diff", theme="ansi_dark"))
        else:
            con.print(prop.body[:1000])

        choice = con.input("[bold][a]ceptar / [e]ditar / [r]echazar / [s]altar: [/bold]").strip().lower()
        if choice == "a":
            target = apply_proposal(corpus, prop, edited=False)
            con.print(f"[green]Applied -> {target}[/green]")
        elif choice == "e":
            editor = os.getenv("EDITOR", "vi")
            subprocess.run([editor, str(prop.inbox_path)], check=False)
            reloaded = frontmatter.load(prop.inbox_path)
            prop.body = reloaded.content
            target = apply_proposal(corpus, prop, edited=True)
            con.print(f"[green]Edited & applied -> {target}[/green]")
        elif choice == "r":
            reason = con.input("Motivo del rechazo (opcional): ").strip()
            reject_proposal(corpus, prop, reason=reason)
            con.print("[yellow]Rejected and logged.[/yellow]")
        else:
            con.print("[dim]Skipped.[/dim]")
