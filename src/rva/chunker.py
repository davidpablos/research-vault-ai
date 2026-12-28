"""Structural Markdown chunker preserving line numbers, Obsidian syntax, and atomic blocks.

Guarantees:
- Splits by `#`, `##`, `###` headings and records exact 1-based `start_line` and `end_line`.
- Injects breadcrumb into `indexed_text` (`Documento: ... | Tipo: ... | Sección: ...`)
  without modifying the displayed `text`.
- Never splits atomic blocks when subdividing large sections (~1200–1800 chars):
  fenced code (``` / ~~~), display LaTeX ($$...$$), tables, and Obsidian callouts (> [!type]).
- Normalizes Obsidian wikilinks (`[[note|alias]]` -> `alias`) for indexing while preserving
  extracted wikilinks in metadata.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

CHUNKER_VERSION = "2.0.0"

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.*)$")
_EMBED_RE = re.compile(r"!\[\[([^\]]+)\]\]")
_WIKILINK_RE = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")
_CALLOUT_START_RE = re.compile(r"^\s*>\s*\[![^\]]+\]")


@dataclass(frozen=True)
class Chunk:
    heading_path: str
    start_line: int
    end_line: int
    text: str
    indexed_text: str
    breadcrumb: str
    wikilinks: list[str] = field(default_factory=list)


@dataclass
class _AtomicUnit:
    start_line: int
    end_line: int
    lines: list[str]


def extract_wikilinks(text: str) -> list[str]:
    """Extract target note names from Obsidian wikilinks (`[[target]]` or `[[target|alias]]`)."""
    # Strip embeds first so ![[img.png]] is not treated as a note link
    without_embeds = _EMBED_RE.sub("", text)
    links: list[str] = []
    for match in _WIKILINK_RE.finditer(without_embeds):
        target = match.group(1).strip()
        if target and target not in links:
            links.append(target)
    return links


def normalize_obsidian_for_index(text: str) -> str:
    """Convert `[[note|alias]]` -> `alias` and remove `![[embed]]` for clean retrieval indexing."""
    no_embeds = _EMBED_RE.sub("", text)

    def _replace_link(m: re.Match[str]) -> str:
        target = m.group(1).strip()
        alias = m.group(2).strip() if m.group(2) else ""
        if alias:
            return alias
        return target.split("#")[0].split("/")[-1]

    return _WIKILINK_RE.sub(_replace_link, no_embeds)


def _split_into_atomic_units(lines: list[str], base_line: int) -> list[_AtomicUnit]:
    """Group lines into indivisible blocks: fenced code, $$ math, tables, Obsidian callouts, paragraphs."""
    units: list[_AtomicUnit] = []
    n = len(lines)
    i = 0

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # 1. Fenced code block (``` or ~~~)
        if stripped.startswith("```") or stripped.startswith("~~~"):
            fence = "```" if stripped.startswith("```") else "~~~"
            start = i
            i += 1
            while i < n and not lines[i].strip().startswith(fence):
                i += 1
            if i < n:
                i += 1  # include closing fence
            units.append(_AtomicUnit(base_line + start, base_line + i - 1, lines[start:i]))
            continue

        # 2. Display LaTeX block ($$ ... $$)
        if stripped.startswith("$$"):
            start = i
            if stripped == "$$" or not stripped.endswith("$$") or len(stripped) == 2:
                i += 1
                while i < n and not lines[i].strip().endswith("$$"):
                    i += 1
                if i < n:
                    i += 1
            else:
                i += 1
            units.append(_AtomicUnit(base_line + start, base_line + i - 1, lines[start:i]))
            continue

        # 3. Obsidian callout (> [!info] ... consecutive > lines)
        if _CALLOUT_START_RE.match(line):
            start = i
            i += 1
            while i < n and lines[i].lstrip().startswith(">"):
                i += 1
            units.append(_AtomicUnit(base_line + start, base_line + i - 1, lines[start:i]))
            continue

        # 4. Markdown table (lines containing '|' with header/separator or consecutive pipe rows)
        if stripped.startswith("|") or (
            "|" in stripped and i + 1 < n and re.match(r"^\s*\|?[\s:-]+\|[\s|:-]*$", lines[i + 1])
        ):
            start = i
            i += 1
            while i < n and lines[i].strip() and "|" in lines[i]:
                i += 1
            units.append(_AtomicUnit(base_line + start, base_line + i - 1, lines[start:i]))
            continue

        # 5. Normal paragraph / list block until blank line or next atomic structure
        start = i
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if not nxt:
                break
            if (
                nxt.startswith("```")
                or nxt.startswith("~~~")
                or nxt.startswith("$$")
                or _CALLOUT_START_RE.match(lines[i])
                or nxt.startswith("|")
            ):
                break
            i += 1
        units.append(_AtomicUnit(base_line + start, base_line + i - 1, lines[start:i]))

    return units


def compute_body_start_line(raw_file_text: str) -> int:
    """Return 1-based line number where Markdown body starts after YAML frontmatter."""
    lines = raw_file_text.splitlines()
    if lines and lines[0].strip() == "---":
        for idx in range(1, len(lines)):
            if lines[idx].strip() in ("---", "..."):
                return idx + 2
    return 1


def chunk_markdown(
    body: str,
    *,
    title: str,
    doc_type: str,
    body_start_line: int = 1,
    target_chars: int = 1500,
    max_chars: int = 1800,
) -> list[Chunk]:
    """Chunk Markdown body structurally by headings while protecting atomic blocks."""
    lines = body.splitlines()
    if not lines:
        return []

    # First pass: split into sections by H1..H3 (ignoring headings inside code fences)
    sections: list[tuple[str, int, list[str]]] = []
    heading_stack: list[tuple[int, str]] = []
    current_lines: list[str] = []
    current_start = body_start_line
    current_heading_path = title
    in_fence: str | None = None

    for offset, line in enumerate(lines):
        line_no = body_start_line + offset
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            fence = "```" if stripped.startswith("```") else "~~~"
            if in_fence is None:
                in_fence = fence
            elif in_fence == fence:
                in_fence = None
            current_lines.append(line)
            continue

        m = _HEADING_RE.match(line) if in_fence is None else None
        if m:
            if any(ln.strip() for ln in current_lines):
                sections.append((current_heading_path, current_start, current_lines))
            level = len(m.group(1))
            heading_text = m.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, heading_text))
            current_heading_path = " > ".join(h for _, h in heading_stack)
            current_start = line_no
            current_lines = [line]
        else:
            current_lines.append(line)

    if any(ln.strip() for ln in current_lines):
        sections.append((current_heading_path, current_start, current_lines))

    # Second pass: group atomic units inside each section respecting target_chars/max_chars
    chunks: list[Chunk] = []
    for heading_path, sec_start, sec_lines in sections:
        units = _split_into_atomic_units(sec_lines, sec_start)
        if not units:
            continue

        buf_units: list[_AtomicUnit] = []
        buf_len = 0

        def _flush(collected: list[_AtomicUnit], h_path: str = heading_path) -> None:
            if not collected:
                return
            raw_text = "\n\n".join("\n".join(u.lines) for u in collected).strip()
            if not raw_text:
                return
            breadcrumb = f"Documento: {title} | Tipo: {doc_type} | Sección: {h_path}"
            norm_text = normalize_obsidian_for_index(raw_text)
            indexed = f"{breadcrumb}\n\n{norm_text}"
            chunks.append(
                Chunk(
                    heading_path=h_path,
                    start_line=collected[0].start_line,
                    end_line=collected[-1].end_line,
                    text=raw_text,
                    indexed_text=indexed,
                    breadcrumb=breadcrumb,
                    wikilinks=extract_wikilinks(raw_text),
                )
            )

        for unit in units:
            unit_text = "\n".join(unit.lines)
            unit_len = len(unit_text)
            # If adding this unit exceeds target and we already have content, flush first.
            # Note: an individual atomic unit larger than max_chars stays intact (never split!).
            if buf_units and (buf_len + unit_len + 2 > target_chars or buf_len + unit_len > max_chars):
                _flush(buf_units)
                buf_units = []
                buf_len = 0
            buf_units.append(unit)
            buf_len += unit_len + 2

        _flush(buf_units)

    return chunks
