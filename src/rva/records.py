"""Structured record queries, sandboxed paginated file reader, and `grep_corpus` (`records.py`)."""

from __future__ import annotations

import difflib
import fnmatch
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rva.config import CorpusProfile
from rva.index import EXCLUDED_DIR_NAMES, discover_corpus_files
from rva.storage.base import KnowledgeStore


class SandboxPathError(PermissionError):
    """Raised when a requested path escapes the active corpus roots."""


@dataclass(frozen=True)
class GrepMatch:
    rel_path: str
    line_number: int
    line: str


def query_records(
    store: KnowledgeStore,
    corpus_name: str,
    doc_type: str,
    *,
    filters: dict[str, Any] | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    group_by: str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Run a strictly parameterized, allowlist-validated structured query over indexed records."""
    return store.query_records(
        corpus_name,
        doc_type,
        filters=filters,
        date_from=date_from,
        date_to=date_to,
        group_by=group_by,
        limit=limit,
    )


def resolve_sandboxed_path(corpus: CorpusProfile, rel_path: str) -> Path:
    """Resolve `rel_path` strictly inside corpus roots (`read_roots` + `write_root`)."""
    if not rel_path or "\x00" in rel_path:
        raise SandboxPathError("Empty or null-byte path rejected.")
    raw = Path(rel_path)
    if raw.is_absolute() or ".." in raw.parts:
        raise SandboxPathError(f"Path traversal blocked: {rel_path!r}")

    for root in corpus.all_roots:
        root_resolved = root.resolve()
        candidate = (root_resolved / raw).resolve()
        if not candidate.is_relative_to(root_resolved):
            raise SandboxPathError(f"Path escapes sandbox root: {rel_path!r}")
        if candidate.is_file():
            return candidate
        # Also allow root-prefixed collision paths (e.g. `<root_name>/sub/note.md`)
        if raw.parts and raw.parts[0] == root_resolved.name and len(raw.parts) > 1:
            candidate2 = (root_resolved / Path(*raw.parts[1:])).resolve()
            if candidate2.is_relative_to(root_resolved) and candidate2.is_file():
                return candidate2

    # Not found -> compute helpful recovery suggestions for the LLM
    all_rel = [rel for _, _, rel in discover_corpus_files(corpus)]
    suggestions = difflib.get_close_matches(rel_path, all_rel, n=5, cutoff=0.4)
    hint = (
        f" Did you mean one of: {suggestions}? Or call list_topics() first."
        if suggestions
        else " Call list_topics() or search_knowledge() to discover valid paths."
    )
    raise FileNotFoundError(f"File {rel_path!r} not found in corpus {corpus.name!r}.{hint}")


def read_corpus_source(
    corpus: CorpusProfile,
    rel_path: str,
    *,
    start_line: int = 1,
    max_lines: int = 120,
) -> dict[str, Any]:
    """Read a paginated slice of a file inside the corpus sandbox."""
    target = resolve_sandboxed_path(corpus, rel_path)
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    total_lines = len(lines)
    start = max(1, int(start_line))
    count = max(1, min(int(max_lines), 400))
    end = min(total_lines, start + count - 1)
    numbered = [f"{i}: {lines[i - 1]}" for i in range(start, end + 1)]
    return {
        "rel_path": rel_path,
        "start_line": start,
        "end_line": end,
        "total_lines": total_lines,
        "truncated": end < total_lines,
        "content": "\n".join(numbered),
    }


def grep_corpus(
    corpus: CorpusProfile,
    pattern: str,
    *,
    path_glob: str | None = None,
    max_results: int = 50,
    timeout_s: float = 5.0,
    use_ripgrep: bool = True,
) -> list[GrepMatch]:
    """Literal or regex search over corpus roots with result cap and timeout.

    Uses `rg` (ripgrep) when available, falling back to Python `re`.
    """
    if not pattern:
        return []
    safe_limit = max(1, min(int(max_results), 200))
    rg_bin = shutil.which("rg") if use_ripgrep else None

    if rg_bin:
        matches: list[GrepMatch] = []
        for root in corpus.all_roots:
            if not root.exists():
                continue
            cmd = [
                rg_bin,
                "--no-heading",
                "--line-number",
                "--color=never",
                "--max-count",
                str(safe_limit),
                "--glob",
                "*.md",
                "--glob",
                "!_inbox/**",
                "--glob",
                "!.obsidian/**",
                "--glob",
                "!.trash/**",
            ]
            if path_glob:
                cmd.extend(["--glob", path_glob])
            cmd.extend(["--", pattern, str(root)])
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                break
            for raw_line in proc.stdout.splitlines():
                parts = raw_line.split(":", 2)
                if len(parts) < 3:
                    continue
                file_path, line_no_str, text = parts
                try:
                    rel = Path(file_path).resolve().relative_to(root.resolve()).as_posix()
                    line_no = int(line_no_str)
                except (ValueError, OSError):
                    continue
                matches.append(GrepMatch(rel_path=rel, line_number=line_no, line=text.strip()))
                if len(matches) >= safe_limit:
                    return matches
        return matches

    # Pure Python fallback
    compiled = re.compile(pattern, re.IGNORECASE)
    matches = []
    for _root, abs_path, rel_path in discover_corpus_files(corpus):
        if any(p in EXCLUDED_DIR_NAMES for p in Path(rel_path).parts):
            continue
        if path_glob and not fnmatch.fnmatch(rel_path, path_glob):
            continue
        for idx, line in enumerate(abs_path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if compiled.search(line):
                matches.append(GrepMatch(rel_path=rel_path, line_number=idx, line=line.strip()))
                if len(matches) >= safe_limit:
                    return matches
    return matches
