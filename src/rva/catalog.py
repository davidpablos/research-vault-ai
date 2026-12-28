"""Entity normalization catalog (`catalog/<corpus>.yaml`) + deterministic secret/PII redactor."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class RedactionResult:
    cleaned_text: str
    findings: list[str] = field(default_factory=list)

    @property
    def had_sensitive_data(self) -> bool:
        return bool(self.findings)


_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b")),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9\-_]{20,}\b")),
    ("generic_api_key", re.compile(r"\b(?:api[_-]?key|token|secret)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{16,}['\"]?", re.I)),
    ("private_key_block", re.compile(r"-----BEGIN [A-Z ]+PRIVATE KEY-----.*?-----END [A-Z ]+PRIVATE KEY-----", re.S)),
    ("bearer_jwt", re.compile(r"\bBearer\s+[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+\b")),
    ("email_pii", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
]

_NOISE_LINE_PATTERNS = (
    re.compile(r"^\s*(ok|gracias|thanks|thx|lgtm|sent from my iphone)\s*[.!]?\s*$", re.I),
)


class EntityCatalog:
    """Normalizes service names, MITRE ATT&CK techniques, and aliases to canonical IDs."""

    def __init__(self, alias_map: dict[str, str] | None = None) -> None:
        self._alias_to_canonical: dict[str, str] = {
            k.lower().strip(): v for k, v in (alias_map or {}).items()
        }

    @classmethod
    def from_yaml(cls, path: Path | str | None) -> EntityCatalog:
        if path is None:
            return cls()
        p = Path(path).expanduser()
        if not p.is_file():
            return cls()
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        alias_map: dict[str, str] = {}
        for key, entry in (data.get("entities") or {}).items():
            canonical = str(entry.get("canonical") or key).strip()
            alias_map[key.lower().strip()] = canonical
            alias_map[canonical.lower().strip()] = canonical
            for alias in entry.get("aliases") or []:
                alias_map[str(alias).lower().strip()] = canonical
        return cls(alias_map)

    def normalize(self, value: str) -> str:
        key = value.lower().strip()
        return self._alias_to_canonical.get(key, value.strip())

    def normalize_list(self, values: list[str]) -> list[str]:
        out: list[str] = []
        for v in values:
            norm = self.normalize(v)
            if norm and norm not in out:
                out.append(norm)
        return out


def sanitize_and_redact(text: str, *, redact_emails: bool = True) -> RedactionResult:
    """Deterministically clean ticket noise and mask secrets/PII before writing to corpus."""
    findings: list[str] = []
    cleaned = text

    for name, pat in _SECRET_PATTERNS:
        if name == "email_pii" and not redact_emails:
            continue
        if pat.search(cleaned):
            findings.append(name)
            cleaned = pat.sub(f"[REDACTED:{name}]", cleaned)

    # Collapse repetitive stack-trace frames (>12 consecutive "at ..." or "File ..." lines)
    out_lines: list[str] = []
    frame_run = 0
    for line in cleaned.splitlines():
        if any(p.match(line) for p in _NOISE_LINE_PATTERNS):
            continue
        is_frame = bool(re.match(r"^\s*(at\s+\S+\(|File\s+\".*\", line \d+)", line))
        if is_frame:
            frame_run += 1
            if frame_run <= 6:
                out_lines.append(line)
            elif frame_run == 7:
                out_lines.append("    ... [stack trace frames truncated] ...")
        else:
            frame_run = 0
            out_lines.append(line)

    return RedactionResult(cleaned_text="\n".join(out_lines).strip() + "\n", findings=findings)
