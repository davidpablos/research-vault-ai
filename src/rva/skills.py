"""Portable Agent Skills loader following the open agentskills.io specification.

Supports progressive disclosure:
- `discover_skills()` loads ONLY `name` and `description` (~50 tokens/skill).
- `load_skill(name)` loads the full Markdown body + optional `references/` on demand.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import frontmatter


@dataclass(frozen=True)
class SkillSummary:
    name: str
    description: str
    path: Path


@dataclass(frozen=True)
class SkillDocument:
    name: str
    description: str
    body: str
    path: Path
    references: dict[str, str] = field(default_factory=dict)

    def render_full(self) -> str:
        sections = [self.body.strip()]
        for ref_name, ref_text in sorted(self.references.items()):
            sections.append(f"\n---\n### Reference: {ref_name}\n\n{ref_text.strip()}")
        return "\n".join(sections)


class SkillRegistry:
    """Discovers and loads portable SKILL.md files from skills/."""

    def __init__(self, skills_dir: Path | str = "skills") -> None:
        self.skills_dir = Path(skills_dir).expanduser().resolve()
        self._index: dict[str, SkillSummary] = {}
        self.refresh()

    def refresh(self) -> None:
        self._index.clear()
        if not self.skills_dir.is_dir():
            return
        for skill_file in sorted(self.skills_dir.glob("*/SKILL.md")):
            post = frontmatter.load(skill_file)
            name = str(post.metadata.get("name") or skill_file.parent.name).strip()
            description = str(post.metadata.get("description") or "").strip()
            self._index[name] = SkillSummary(name=name, description=description, path=skill_file)

    def list_summaries(self) -> list[SkillSummary]:
        return [self._index[k] for k in sorted(self._index)]

    def render_discovery_index(self) -> str:
        """Compact index injected into system prompt (progressive disclosure)."""
        if not self._index:
            return "No skills installed."
        lines = ["Available skills (call `load_skill(name)` to read full instructions):"]
        for s in self.list_summaries():
            lines.append(f"- `{s.name}`: {s.description}")
        return "\n".join(lines)

    def load_skill(self, name: str, include_references: bool = True) -> SkillDocument:
        if name not in self._index:
            available = ", ".join(sorted(self._index)) or "(none)"
            raise KeyError(f"Unknown skill {name!r}. Available skills: {available}")
        summary = self._index[name]
        post = frontmatter.load(summary.path)
        refs: dict[str, str] = {}
        refs_dir = summary.path.parent / "references"
        if include_references and refs_dir.is_dir():
            for ref_file in sorted(refs_dir.glob("*.md")):
                refs[ref_file.name] = ref_file.read_text(encoding="utf-8")
        return SkillDocument(
            name=summary.name,
            description=summary.description,
            body=post.content,
            path=summary.path,
            references=refs,
        )
