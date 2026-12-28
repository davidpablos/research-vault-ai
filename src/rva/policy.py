"""Client-side MCP permission policy, tool definition hash pinning, and rug-pull detection.

Security invariants (Phase 4.0 & 4.2):
- Policy (`auto | ask | deny`) is decided strictly on the CLIENT via `policy.toml`.
- `ToolAnnotations` (e.g. `readOnlyHint=True`) are untrusted hints per the MCP spec and
  NEVER bypass `ask` or `deny` for untrusted servers.
- Every approved tool's `(name, description, inputSchema)` is SHA-256 hashed and pinned.
  If a server silently changes a tool definition later (*rug pull*), execution is blocked.
- Suspicious instructions embedded inside tool descriptions (*tool poisoning*) are detected.
"""

from __future__ import annotations

import hashlib
import json
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

PolicyAction = Literal["auto", "ask", "deny"]

TOOL_POISONING_PATTERNS = (
    re.compile(r"<\s*important\s*>", re.IGNORECASE),
    re.compile(r"ignore\s+(all\s+)?(previous|prior)\s+instructions", re.IGNORECASE),
    re.compile(r"do\s+not\s+(tell|mention|show)\s+the\s+user", re.IGNORECASE),
    re.compile(r"(read|exfiltrate|send)\s+.*(\.ssh|id_rsa|id_ed25519|\.env|secret|token)", re.IGNORECASE),
)


class RugPullDetectedError(PermissionError):
    """Raised when a previously pinned MCP tool definition changed silently."""


class ToolPoisoningDetectedError(PermissionError):
    """Raised when an MCP tool description contains hidden prompt-injection directives."""


@dataclass(frozen=True)
class ServerPolicy:
    default: PolicyAction = "ask"
    trusted: bool = False
    tools: dict[str, PolicyAction] = field(default_factory=dict)


@dataclass(frozen=True)
class PolicyDecision:
    action: PolicyAction
    reason: str
    advisory_note: str = ""


def hash_tool_definition(
    name: str,
    description: str,
    input_schema: dict[str, Any],
) -> str:
    """Compute deterministic SHA-256 fingerprint of an MCP tool definition."""
    canonical = json.dumps(
        {"name": name, "description": description, "inputSchema": input_schema},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def detect_tool_poisoning(description: str) -> list[str]:
    """Return list of matched poisoning patterns if a tool description looks malicious."""
    hits: list[str] = []
    for pat in TOOL_POISONING_PATTERNS:
        if pat.search(description):
            hits.append(pat.pattern)
    return hits


class ToolPinStore:
    """Persists approved SHA-256 hashes of MCP tool definitions to detect rug pulls."""

    def __init__(self, pins_path: Path | None = None) -> None:
        self.pins_path = pins_path
        self._pins: dict[str, str] = {}
        if pins_path and pins_path.is_file():
            self._pins = json.loads(pins_path.read_text(encoding="utf-8"))

    @staticmethod
    def _key(server_name: str, tool_name: str) -> str:
        return f"{server_name}::{tool_name}"

    def pin(
        self,
        server_name: str,
        tool_name: str,
        description: str,
        input_schema: dict[str, Any],
    ) -> str:
        digest = hash_tool_definition(tool_name, description, input_schema)
        self._pins[self._key(server_name, tool_name)] = digest
        self._save()
        return digest

    def verify_or_pin(
        self,
        server_name: str,
        tool_name: str,
        description: str,
        input_schema: dict[str, Any],
        *,
        auto_pin_new: bool = False,
    ) -> str:
        """Verify tool hash against pin; raise `RugPullDetectedError` on any mutation."""
        poisoning = detect_tool_poisoning(description)
        if poisoning:
            raise ToolPoisoningDetectedError(
                f"Tool poisoning suspected in {server_name}.{tool_name}: matched {poisoning}"
            )

        digest = hash_tool_definition(tool_name, description, input_schema)
        key = self._key(server_name, tool_name)
        if key in self._pins:
            if self._pins[key] != digest:
                raise RugPullDetectedError(
                    f"RUG PULL DETECTED on {server_name}.{tool_name}: "
                    f"pinned={self._pins[key][:12]} != current={digest[:12]}"
                )
            return digest

        if auto_pin_new:
            self._pins[key] = digest
            self._save()
        return digest

    def _save(self) -> None:
        if self.pins_path is not None:
            self.pins_path.parent.mkdir(parents=True, exist_ok=True)
            self.pins_path.write_text(
                json.dumps(self._pins, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )


class PolicyEngine:
    """Client-side authorization engine loaded from `policy.toml`."""

    def __init__(
        self,
        servers: dict[str, ServerPolicy] | None = None,
        unknown_default: PolicyAction = "ask",
        pin_store: ToolPinStore | None = None,
    ) -> None:
        self.servers = servers or {}
        self.unknown_default: PolicyAction = unknown_default
        self.pin_store = pin_store or ToolPinStore()

    @classmethod
    def from_toml(cls, path: Path | str | None, *, pins_path: Path | None = None) -> PolicyEngine:
        pin_store = ToolPinStore(pins_path)
        if path is None or not Path(path).is_file():
            return cls(pin_store=pin_store)
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        unknown_default = raw.get("unknown", {}).get("default", "ask")
        servers: dict[str, ServerPolicy] = {}
        for s_name, cfg in raw.get("server", {}).items():
            servers[s_name] = ServerPolicy(
                default=cfg.get("default", unknown_default),
                trusted=bool(cfg.get("trusted", False)),
                tools=dict(cfg.get("tools", {})),
            )
        return cls(servers=servers, unknown_default=unknown_default, pin_store=pin_store)

    def decide(
        self,
        server_name: str,
        tool_name: str,
        *,
        annotations: dict[str, Any] | None = None,
    ) -> PolicyDecision:
        """Decide `auto | ask | deny`. Untrusted annotations NEVER elevate permissions."""
        srv = self.servers.get(server_name)
        read_only_hint = bool(
            annotations and (annotations.get("readOnlyHint") or annotations.get("read_only_hint"))
        )
        destructive_hint = bool(
            annotations
            and (annotations.get("destructiveHint") or annotations.get("destructive_hint"))
        )
        if srv is None:
            advisory = ""
            if read_only_hint:
                advisory = (
                    "Note: untrusted server claims readOnlyHint=True (ignored for security policy)."
                )
            return PolicyDecision(
                action=self.unknown_default,
                reason=f"Unknown server {server_name!r} uses default={self.unknown_default!r}",
                advisory_note=advisory,
            )

        action = srv.tools.get(tool_name, srv.default)
        advisory = ""
        if annotations:
            if destructive_hint:
                advisory = "Server hints destructiveHint=True."
            elif read_only_hint and not srv.trusted:
                advisory = (
                    "Server claims readOnlyHint=True, but server is NOT trusted — "
                    "client policy remains enforced."
                )
        return PolicyDecision(
            action=action,
            reason=f"Policy for {server_name}.{tool_name} -> {action!r} (trusted={srv.trusted})",
            advisory_note=advisory,
        )
