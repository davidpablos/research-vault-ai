"""Configuration and multi-corpus profile management (`corpora.toml` + env)."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class ModelPricing:
    """Estimated cost in EUR per 1M tokens."""

    input_per_m: float
    output_per_m: float
    cache_read_per_m: float
    cache_write_per_m: float = 0.0


DEFAULT_PRICING: dict[str, ModelPricing] = {
    "gemini-2.5-flash": ModelPricing(0.14, 0.55, 0.035, 0.14),
    "gemini-2.5-pro": ModelPricing(1.15, 9.20, 0.29, 1.15),
    "gemini-2.0-flash": ModelPricing(0.09, 0.37, 0.023, 0.09),
    "claude-haiku-4-5": ModelPricing(0.92, 4.60, 0.092, 1.15),
    "claude-sonnet-4-5": ModelPricing(2.76, 13.80, 0.276, 3.45),
    "local": ModelPricing(0.0, 0.0, 0.0, 0.0),
}


@dataclass(frozen=True)
class CorpusProfile:
    """Isolated configuration for one knowledge corpus (e.g. personal, cpts, work)."""

    name: str
    write_root: Path
    read_roots: tuple[Path, ...]
    state_dir: Path
    database_url: str = "postgresql://rva:rva_dev_password@127.0.0.1:5432/research_vault"
    embed_model: str = "intfloat/multilingual-e5-small"
    embed_dim: int = 384
    catalog_path: Path | None = None

    def ensure_write_structure(self) -> None:
        """Create standard subdirectories inside write_root (never touches read_roots)."""
        for sub in ("sources", "briefs", "topics", "records", "mocs", "_inbox"):
            (self.write_root / sub).mkdir(parents=True, exist_ok=True)

    @property
    def all_roots(self) -> tuple[Path, ...]:
        """Deduplicated ordered tuple of read_roots + write_root."""
        seen: set[Path] = set()
        roots: list[Path] = []
        for root in (*self.read_roots, self.write_root):
            resolved = root.resolve()
            if resolved not in seen:
                seen.add(resolved)
                roots.append(resolved)
        return tuple(roots)


@dataclass(frozen=True)
class LLMConfig:
    """LLM provider and model selection (never hardcoded inside application logic)."""

    provider: str = "gemini"  # gemini | openai_compat
    fast_model: str = "gemini-2.5-flash"
    synthesis_model: str = "gemini-2.5-pro"
    openai_base_url: str = "http://127.0.0.1:11434/v1"
    openai_api_key: str = "ollama"
    timeout_s: float = 45.0
    max_retries: int = 3


@dataclass
class AppConfig:
    """Top-level configuration loaded from corpora.toml and environment."""

    corpora: dict[str, CorpusProfile]
    llm: LLMConfig = field(default_factory=LLMConfig)
    traces_dir: Path = Path("traces")
    skills_dir: Path = Path("skills")
    pricing: dict[str, ModelPricing] = field(default_factory=lambda: dict(DEFAULT_PRICING))

    def get_corpus(self, name: str) -> CorpusProfile:
        if name not in self.corpora:
            available = ", ".join(sorted(self.corpora)) or "(none)"
            raise KeyError(f"Unknown corpus {name!r}. Available corpora: {available}")
        return self.corpora[name]


def _expand(path_str: str, base_dir: Path | None = None) -> Path:
    p = Path(path_str).expanduser()
    if not p.is_absolute() and base_dir is not None:
        p = (base_dir / p).resolve()
    return p


def load_config(config_path: Path | str | None = None) -> AppConfig:
    """Load configuration from corpora.toml (falling back to corpora.toml.example) and env."""
    load_dotenv()

    if config_path is not None:
        path = Path(config_path).expanduser().resolve()
    else:
        cwd = Path.cwd()
        candidate = cwd / "corpora.toml"
        path = candidate if candidate.exists() else cwd / "corpora.toml.example"

    raw: dict = {}
    base_dir = path.parent if path.exists() else Path.cwd()
    if path.exists():
        raw = tomllib.loads(path.read_text(encoding="utf-8"))

    defaults = raw.get("defaults", {})
    default_db_url = (
        os.getenv("DATABASE_URL")
        or defaults.get("database_url")
        or "postgresql://rva:rva_dev_password@127.0.0.1:5432/research_vault"
    )
    default_embed_model = os.getenv("RVA_EMBED_MODEL") or defaults.get(
        "embed_model", "intfloat/multilingual-e5-small"
    )
    default_embed_dim = int(os.getenv("RVA_EMBED_DIM") or defaults.get("embed_dim", 384))

    corpora: dict[str, CorpusProfile] = {}
    for name, cfg in raw.get("corpus", {}).items():
        write_root = _expand(cfg["write_root"], base_dir)
        read_roots = tuple(_expand(r, base_dir) for r in cfg.get("read_roots", []))
        state_dir = _expand(
            cfg.get("state_dir")
            or cfg.get("index_dir", f"~/.local/share/research-vault-ai/{name}"),
            base_dir,
        )
        cat_raw = cfg.get("catalog_path")
        catalog_path = _expand(cat_raw, base_dir) if cat_raw else None
        corpora[name] = CorpusProfile(
            name=name,
            write_root=write_root,
            read_roots=read_roots,
            state_dir=state_dir,
            database_url=os.getenv("DATABASE_URL") or cfg.get("database_url", default_db_url),
            embed_model=cfg.get("embed_model", default_embed_model),
            embed_dim=int(cfg.get("embed_dim", default_embed_dim)),
            catalog_path=catalog_path,
        )

    llm_cfg = LLMConfig(
        provider=os.getenv("RVA_LLM_PROVIDER", "gemini"),
        fast_model=os.getenv("RVA_MODEL_FAST", "gemini-2.5-flash"),
        synthesis_model=os.getenv("RVA_MODEL_SYNTHESIS", "gemini-2.5-pro"),
        openai_base_url=os.getenv("RVA_OPENAI_BASE_URL", "http://127.0.0.1:11434/v1"),
        openai_api_key=os.getenv("RVA_OPENAI_API_KEY", "ollama"),
        timeout_s=float(os.getenv("RVA_LLM_TIMEOUT_S", "45.0")),
        max_retries=int(os.getenv("RVA_LLM_MAX_RETRIES", "3")),
    )

    return AppConfig(
        corpora=corpora,
        llm=llm_cfg,
        traces_dir=_expand(os.getenv("RVA_TRACES_DIR", "traces"), base_dir),
        skills_dir=_expand(os.getenv("RVA_SKILLS_DIR", "skills"), base_dir),
    )


def estimate_cost_eur(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    pricing_table: dict[str, ModelPricing] | None = None,
) -> float:
    """Compute estimated EUR cost from token counts and pricing table."""
    table = pricing_table or DEFAULT_PRICING
    pricing = table.get(model)
    if pricing is None:
        # Match by prefix for versioned model names (e.g. gemini-2.5-flash-001)
        for key, candidate in table.items():
            if model.startswith(key):
                pricing = candidate
                break
    if pricing is None:
        pricing = table["local"]

    billable_input = max(0, input_tokens - cache_read_tokens)
    cost = (
        (billable_input / 1_000_000) * pricing.input_per_m
        + (output_tokens / 1_000_000) * pricing.output_per_m
        + (cache_read_tokens / 1_000_000) * pricing.cache_read_per_m
        + (cache_write_tokens / 1_000_000) * pricing.cache_write_per_m
    )
    return round(cost, 6)
