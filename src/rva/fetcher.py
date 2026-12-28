"""Hardened anti-SSRF web fetcher with IP pinning, manual redirects, and deterministic quality gate.

Security invariants:
1. Schemes restricted strictly to http/https; ports restricted to 80/443.
2. Every resolved IP must be strictly global (`ip.is_global`), explicitly rejecting
   NAT64 (`64:ff9b::/96`), 6to4 (`2002::/16`), and IPv4-mapped IPv6 (`::ffff:0:0/96`).
3. Connects directly to the validated pinned IP while sending the original `Host` header
   and TLS `sni_hostname` — eliminating DNS rebinding TOCTOU.
4. Manual redirect handling (max 3 hops), re-validating every `Location` target.
5. Streaming `max_bytes` cap (2 MiB), strict timeout, `Content-Type` allowlist.
6. Local HTML -> Markdown extraction with `trafilatura` + deterministic quality gate.
7. Path-traversal-safe persistence into `<write_root>/sources/<slug>.md` in quarantine
   (`status: draft`, `reviewed: false`, `provenance: web`, `trust: untrusted`).
"""

from __future__ import annotations

import ipaddress
import re
import socket
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urljoin, urlparse

import frontmatter
import httpcore
import httpx
import trafilatura

ALLOWED_SCHEMES = frozenset({"http", "https"})
ALLOWED_PORTS = frozenset({80, 443})
ALLOWED_CONTENT_TYPES = frozenset({"text/html", "text/plain", "text/markdown", "application/xhtml+xml"})
MAX_REDIRECTS = 3
DEFAULT_MAX_BYTES = 2 * 1024 * 1024  # 2 MiB
MIN_USEFUL_CHARS = 120

NAT64_NET = ipaddress.IPv6Network("64:ff9b::/96")
NAT64_LOCAL_NET = ipaddress.IPv6Network("64:ff9b:1::/48")
SIXTOFOUR_NET = ipaddress.IPv6Network("2002::/16")

BLOCK_PAGE_PATTERNS = (
    re.compile(r"\benable\s+javascript\b", re.IGNORECASE),
    re.compile(r"\bplease\s+verify\s+you\s+are\s+a\s+human\b", re.IGNORECASE),
    re.compile(r"\baccess\s+denied\b.*\b403\b", re.IGNORECASE | re.DOTALL),
    re.compile(r"\baccept\s+all\s+cookies\b.*\bcontinue\b", re.IGNORECASE | re.DOTALL),
    re.compile(r"\bcloudflare\b.*\bray\s+id\b", re.IGNORECASE | re.DOTALL),
    re.compile(r"\bcaptcha\b", re.IGNORECASE),
)

ResolverFn = Callable[[str, int], list[str]]


class SSRFError(ValueError):
    """Raised when a URL, IP, port, redirect, or path violates security policy."""


class QualityGateError(ValueError):
    """Raised when extracted content fails deterministic curation quality checks."""


@dataclass(frozen=True)
class FetchedSource:
    url: str
    final_url: str
    pinned_ip: str
    title: str
    markdown: str
    content_type: str
    captured_at: str
    slug: str


def validate_ip_address(ip_str: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """Validate that an IP address is strictly global and not a special tunneling/private range."""
    try:
        addr = ipaddress.ip_address(ip_str.split("%")[0])
    except ValueError as exc:
        raise SSRFError(f"Invalid IP address: {ip_str!r}") from exc

    if isinstance(addr, ipaddress.IPv6Address):
        # Reject IPv4-mapped IPv6 addresses like ::ffff:127.0.0.1 by validating their IPv4 part
        if addr.ipv4_mapped is not None:
            validate_ip_address(str(addr.ipv4_mapped))
        if addr in NAT64_NET or addr in NAT64_LOCAL_NET:
            raise SSRFError(f"Blocked NAT64 IPv6 address: {addr}")
        if addr in SIXTOFOUR_NET:
            raise SSRFError(f"Blocked 6to4 IPv6 address: {addr}")

    if (
        not addr.is_global
        or addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    ):
        raise SSRFError(f"Blocked non-global IP address: {addr}")

    return addr


def default_dns_resolver(hostname: str, port: int) -> list[str]:
    """Resolve hostname via OS getaddrinfo and return unique IP strings."""
    infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    ips: list[str] = []
    for info in infos:
        ip_str = str(info[4][0])
        if ip_str not in ips:
            ips.append(ip_str)
    return ips


def validate_url_and_resolve(url: str, resolver: ResolverFn = default_dns_resolver) -> tuple[str, int, str]:
    """Validate scheme/port/hostname and resolve + validate ALL returned IPs.

    Returns `(hostname, port, pinned_ip)`.
    """
    parsed = urlparse(url)
    if parsed.scheme.lower() not in ALLOWED_SCHEMES:
        raise SSRFError(f"Blocked scheme {parsed.scheme!r}; only http/https allowed")
    if parsed.username or parsed.password:
        raise SSRFError("Credentials in URL are not allowed")
    hostname = parsed.hostname
    if not hostname:
        raise SSRFError(f"Missing hostname in URL: {url!r}")
    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    if port not in ALLOWED_PORTS:
        raise SSRFError(f"Blocked port {port}; only ports 80 and 443 are allowed")

    # Literal IP in hostname: check parseability separately so SSRFError (a ValueError) is never swallowed
    try:
        ipaddress.ip_address(hostname.split("%")[0])
        is_literal_ip = True
    except ValueError:
        is_literal_ip = False

    if is_literal_ip:
        validated = validate_ip_address(hostname)
        return hostname, port, str(validated)

    if hostname.lower() in ("localhost", "localhost.localdomain") or hostname.lower().endswith(
        ".local"
    ):
        raise SSRFError(f"Blocked local hostname: {hostname!r}")

    ips = resolver(hostname, port)
    if not ips:
        raise SSRFError(f"DNS resolution returned no addresses for {hostname!r}")
    validated_ips = [str(validate_ip_address(ip)) for ip in ips]
    return hostname, port, validated_ips[0]


class PinnedIPTransport(httpx.AsyncBaseTransport):
    """Custom httpx transport connecting directly to a pre-validated pinned IP.

    Sends the original `Host` header and sets TLS `sni_hostname` so HTTPS certificate
    verification succeeds while DNS is NEVER re-queried on connect (anti DNS-rebinding).
    """

    def __init__(self, pinned_ip: str, original_host: str, port: int, timeout_s: float = 15.0) -> None:
        self.pinned_ip = pinned_ip
        self.original_host = original_host
        self.port = port
        self._pool = httpcore.AsyncConnectionPool(
            max_connections=10,
            max_keepalive_connections=2,
            keepalive_expiry=5.0,
        )
        self._timeout_s = timeout_s

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        ip_obj = ipaddress.ip_address(self.pinned_ip)
        host_bytes = (
            f"[{self.pinned_ip}]".encode("ascii")
            if isinstance(ip_obj, ipaddress.IPv6Address)
            else self.pinned_ip.encode("ascii")
        )
        raw_url = httpcore.URL(
            scheme=request.url.scheme.encode("ascii"),
            host=host_bytes,
            port=self.port,
            target=request.url.raw_path,
        )
        headers = [(k, v) for k, v in request.headers.raw if k.lower() != b"host"]
        host_header = (
            self.original_host
            if self.port in (80, 443)
            else f"{self.original_host}:{self.port}"
        )
        headers.insert(0, (b"host", host_header.encode("ascii")))

        extensions = dict(request.extensions)
        if request.url.scheme == "https":
            extensions["sni_hostname"] = self.original_host.encode("ascii")
        extensions.setdefault(
            "timeout",
            {
                "connect": self._timeout_s,
                "read": self._timeout_s,
                "write": self._timeout_s,
                "pool": self._timeout_s,
            },
        )

        core_req = httpcore.Request(
            method=request.method.encode("ascii"),
            url=raw_url,
            headers=headers,
            content=request.stream,
            extensions=extensions,
        )
        core_resp = await self._pool.handle_async_request(core_req)
        return httpx.Response(
            status_code=core_resp.status,
            headers=core_resp.headers,
            stream=core_resp.stream,
            extensions=core_resp.extensions,
            request=request,
        )

    async def aclose(self) -> None:
        await self._pool.aclose()


def slugify(text: str, max_len: int = 64) -> str:
    """Create a strict alphanumeric + hyphen slug safe for filenames (no path traversal)."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    if not cleaned:
        cleaned = "source"
    return cleaned[:max_len].strip("-") or "source"


def sanitize_markdown_blocks(md: str) -> str:
    """Close unclosed fenced code blocks and display LaTeX `$$` blocks so the chunker stays intact."""
    lines = md.splitlines()
    in_backtick = False
    in_tilde = False
    math_count = 0

    for line in lines:
        s = line.strip()
        if s.startswith("```") and not in_tilde:
            in_backtick = not in_backtick
        elif s.startswith("~~~") and not in_backtick:
            in_tilde = not in_tilde
        elif not in_backtick and not in_tilde and s == "$$":
            math_count += 1

    out = md.rstrip()
    if in_backtick:
        out += "\n```"
    if in_tilde:
        out += "\n~~~"
    if math_count % 2 == 1:
        out += "\n$$"
    return out + "\n"


def quality_gate(markdown: str, *, min_chars: int = MIN_USEFUL_CHARS) -> str:
    """Deterministic curation gate rejecting short/blocked pages and sanitizing blocks."""
    cleaned = sanitize_markdown_blocks(markdown)
    plain = re.sub(r"\s+", " ", cleaned).strip()
    if len(plain) < min_chars:
        raise QualityGateError(
            f"Extracted content too short ({len(plain)} chars < minimum {min_chars})"
        )
    # Check for block/captcha/cookie walls only when page is relatively short (<2500 chars)
    if len(plain) < 2500:
        for pat in BLOCK_PAGE_PATTERNS:
            if pat.search(plain):
                raise QualityGateError(f"Blocked/wall page detected matching {pat.pattern!r}")
    return cleaned


def extract_markdown_from_html(html: str, url: str = "") -> tuple[str, str]:
    """Extract clean Markdown + title from HTML using local trafilatura (never passes raw HTML to LLM)."""
    title_match = re.search(r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL)
    title = re.sub(r"\s+", " ", title_match.group(1)).strip() if title_match else ""

    extracted = trafilatura.extract(
        html,
        url=url or None,
        output_format="markdown",
        include_tables=True,
        include_formatting=True,
        include_links=False,
    )
    if not extracted:
        # Strip tags conservatively as fallback for simple test HTML
        text_only = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", html, flags=re.I | re.S)
        text_only = re.sub(r"<[^>]+>", "\n", text_only)
        extracted = "\n".join(line.strip() for line in text_only.splitlines() if line.strip())

    if not title:
        for line in extracted.splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
                break
    return title or slugify(urlparse(url).path or "web-source"), extracted


class SafeFetcher:
    """Anti-SSRF async web fetcher with IP pinning, manual redirects, and quality gate."""

    def __init__(
        self,
        *,
        resolver: ResolverFn = default_dns_resolver,
        timeout_s: float = 15.0,
        max_bytes: int = DEFAULT_MAX_BYTES,
        max_redirects: int = MAX_REDIRECTS,
        transport_factory: Callable[[str, str, int], httpx.AsyncBaseTransport] | None = None,
    ) -> None:
        self.resolver = resolver
        self.timeout_s = timeout_s
        self.max_bytes = max_bytes
        self.max_redirects = max_redirects
        self._transport_factory = transport_factory or (
            lambda ip, host, port: PinnedIPTransport(ip, host, port, timeout_s=self.timeout_s)
        )

    async def fetch(self, url: str) -> FetchedSource:
        current_url = url
        pinned_ip = ""

        for _hop in range(self.max_redirects + 1):
            hostname, port, pinned_ip = validate_url_and_resolve(current_url, self.resolver)
            transport = self._transport_factory(pinned_ip, hostname, port)
            async with (
                httpx.AsyncClient(
                    transport=transport,
                    follow_redirects=False,
                    timeout=self.timeout_s,
                    headers={"User-Agent": "research-vault-ai/0.1 (+https://github.com/dpablos/research-vault-ai)"},
                ) as client,
                client.stream("GET", current_url) as resp,
            ):
                if resp.status_code in (301, 302, 303, 307, 308):
                    location = resp.headers.get("location")
                    if not location:
                        raise SSRFError("Redirect without Location header")
                    current_url = urljoin(current_url, location)
                    continue

                if resp.status_code >= 400:
                    raise QualityGateError(f"HTTP {resp.status_code} for {current_url}")

                raw_ct = (resp.headers.get("content-type") or "text/html").split(";")[0].strip().lower()
                if raw_ct not in ALLOWED_CONTENT_TYPES:
                    raise QualityGateError(f"Disallowed Content-Type: {raw_ct!r}")

                chunks: list[bytes] = []
                total = 0
                async for chunk in resp.aiter_bytes():
                    total += len(chunk)
                    if total > self.max_bytes:
                        raise QualityGateError(
                            f"Response exceeded max_bytes limit ({self.max_bytes} bytes)"
                        )
                    chunks.append(chunk)

                raw_text = b"".join(chunks).decode(resp.encoding or "utf-8", errors="replace")
                if raw_ct in ("text/html", "application/xhtml+xml"):
                    title, md = extract_markdown_from_html(raw_text, current_url)
                else:
                    title = slugify(urlparse(current_url).path or hostname)
                    md = raw_text

                clean_md = quality_gate(md)
                captured = datetime.now(UTC).isoformat(timespec="seconds")
                slug = slugify(f"{hostname}-{title}")
                return FetchedSource(
                    url=url,
                    final_url=current_url,
                    pinned_ip=pinned_ip,
                    title=title,
                    markdown=clean_md,
                    content_type=raw_ct,
                    captured_at=captured,
                    slug=slug,
                )

        raise SSRFError(f"Exceeded maximum redirects ({self.max_redirects}) for {url}")


def safe_write_path(write_root: Path, subdir: str, filename: str) -> Path:
    """Resolve target path and strictly enforce containment inside write_root."""
    root = write_root.resolve()
    if "/" in filename or "\\" in filename or ".." in filename:
        raise SSRFError(f"Unsafe filename rejected: {filename!r}")
    target = (root / subdir / filename).resolve()
    if not target.is_relative_to(root):
        raise SSRFError(f"Path traversal blocked: {target} escapes {root}")
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def save_quarantined_source(
    write_root: Path,
    source: FetchedSource,
    *,
    topic: str = "general",
    injection_suspected: bool = False,
    fetcher_mode: str = "local",
) -> Path:
    """Persist fetched source into `sources/<slug>.md` in quarantine (`draft`, `untrusted`)."""
    target = safe_write_path(write_root, "sources", f"{source.slug}.md")
    today = datetime.now(UTC).date().isoformat()
    post = frontmatter.Post(
        source.markdown,
        title=source.title,
        date=today,
        updated=today,
        topic=topic,
        doc_type="source",
        status="draft",
        reviewed=False,
        provenance="web",
        trust="untrusted",
        injection_suspected=injection_suspected,
        source_url=source.final_url,
        captured_at=source.captured_at,
        fetcher_mode=fetcher_mode,
        tags=["web-source"],
    )
    target.write_text(frontmatter.dumps(post) + "\n", encoding="utf-8")
    return target
