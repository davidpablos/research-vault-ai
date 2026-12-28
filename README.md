# research-vault-ai (`rva`)

Incremental Python infrastructure to **research, organize, and query technical knowledge** from first principles (zero magic agent frameworks like LangChain/LlamaIndex/CrewAI):

- **Plane 1 — Acquisition (`research`, `ingest`):** deterministic parallel workflow (`workflow.py`) and reusable autonomous agent loop (`agent.py`) with a **quarantined tool-less reader subagent** (Dual LLM pattern), **IP-pinned anti-SSRF fetcher** (`fetcher.py`), deterministic citation verifier (`verify.py`), and OpenTelemetry GenAI-aligned JSONL tracing (`telemetry.py`).
- **Plane 2 — Organization (`organize`, `review`, `doctor`):** evergreen topic consolidation (`organizer.py`), **3-tier deduplication** (SHA-256, hand-implemented MinHash/LSH, semantic cosine), consistency & `superseded` detection, structured record extraction (`incident`, `rfc`, `adr`, `initiative`) with entity normalization (`catalog/*.yaml`) and secret/PII redaction, deterministic MOCs + NumPy k-means clustering, human-in-the-loop `_inbox/` review (`review.py`) with color diffs and acceptance-rate logging, and vault health checks (`doctor.py`).
- **Plane 3 — Query (100% local, zero API keys):** hybrid RAG powered strictly by **Docker + PostgreSQL 17 + `pgvector`** (HNSW `vector_cosine_ops` + weighted `tsvector` + `pg_trgm` + `JSONB` `query_records`), CPU ONNX embeddings via `fastembed` (`intfloat/multilingual-e5-small`, zero PyTorch), RRF (`k=60`), optional Apache-2.0 cross-encoder reranker (`BAAI/bge-reranker-v2-m3`), `grep_corpus`, and an official **MCP Server** (`mcp_server.py`) with separated `read` and `organizer` toolsets over `stdio` or authenticated loopback `streamable-http`.
- **Plane 4 — Portable Orchestration (`chat`, `skills/`):** all AI instructions live in portable **Agent Skills (`skills/*/SKILL.md`)** usable identically in VS Code Copilot and in `rva`'s own **Mini-Harness** (`harness.py`) with multi-MCP client routing, progressive skill disclosure, client-side `policy.toml` permissions, SHA-256 tool-definition hash pinning (anti-rug-pull & anti-tool-poisoning), and prefix-preserving context compaction.

> **Markdown is the source of truth.** The PostgreSQL + `pgvector` database is a rebuildable derived index stored outside Obsidian vaults.
>
> **¿Nuevo en el proyecto?** Lee el **[Manual de Uso completo en español (`docs/MANUAL.md`)](./docs/MANUAL.md)** con ejemplos paso a paso (PDFs, investigación web, PostgreSQL/`pgvector`, revisión humana y MCP en VS Code Copilot) y las **[Decisiones de Arquitectura (`docs/adr/README.md`)](./docs/adr/README.md)**.

---

## Quickstart (Docker + PostgreSQL + `pgvector`)

Requirements: Python 3.12+ managed by [`uv`](https://docs.astral.sh/uv/) and Docker / Docker Compose.

```bash
cp .env.example .env
cp corpora.toml.example corpora.toml
cp policy.toml.example policy.toml

# 1. Start PostgreSQL 17 with pgvector + pg_trgm (loopback only: 127.0.0.1:5432)
docker compose up -d postgres

# 2. Install Python dependencies (no PyTorch)
uv sync

# 3. Index a corpus into PostgreSQL + pgvector
uv run rva index --corpus personal

# 4. Hybrid search (tsvector/pg_trgm + pgvector HNSW + RRF)
uv run rva search "cómo activar compresión zstd en btrfs" --corpus personal

# 5. Structured record query (allowlist-validated parameterized JSONB SQL)
uv run rva query incident --corpus work --filters '{"severity":"high","services":"svc-pricing-api"}'

# 6. Start the MCP server for VS Code Copilot (stdio) or Streamable HTTP
uv run rva mcp --corpus personal --toolset read
uv run rva mcp --corpus personal --toolset organizer
```

### Sandboxed Docker Compose Profiles

- **Offline plane (`--profile offline`):** `rva-offline` connects **only** to `rva_internal` (`internal: true`, zero internet egress), mounts `read_roots` read-only (`:ro`), and communicates with `postgres` over the internal bridge.
- **Authenticated Streamable HTTP (`--profile http`):** binds strictly to `127.0.0.1:8765`, enforcing `Origin` header validation (anti-DNS-rebinding) and Bearer token authentication.
- **Online plane (`--profile research`):** attaches to both `rva_internal` and `rva_egress` for safe web research.

```bash
docker compose --profile offline up -d
docker compose --profile research run --rm rva-research research "Btrfs zstd compression" --corpus personal
```

---

## Architecture Overview

| Plane | Modules | Key Guarantees |
| :--- | :--- | :--- |
| **Phase 0 · Raw API** | `sandbox.py`, `src/rva/llm.py`, `config.py`, `schemas.py`, `telemetry.py` | Direct `google-genai` SDK + optional OpenAI-compatible/Ollama adapter, Pydantic discriminated unions, backoff retries, JSONL cost traces |
| **Phase 1 · Acquisition** | `fetcher.py`, `verify.py`, `agent.py`, `workflow.py`, `ingest.py` | IP-pinned anti-SSRF (`PinnedIPTransport`), blocks NAT64/6to4/loopback/rebinding, Dual-LLM tool-less reader, 100% deterministic quote verification, quarantine in `sources/` |
| **Phase 2 · RAG & MCP** | `chunker.py`, `embeddings.py`, `storage/postgres.py`, `index.py`, `search.py`, `records.py`, `mcp_server.py` | Structural chunker preserving code/LaTeX/tables/callouts, PostgreSQL `pgvector` HNSW + `tsvector` + `pg_trgm` + JSONB, RRF `k=60`, untrusted content wrapping, split `read` / `organizer` MCP toolsets |
| **Phase 3 · Organizer** | `dedup.py`, `catalog.py`, `organizer.py`, `review.py`, `doctor.py`, `templates/*.base` | Hand-implemented MinHash/LSH + semantic dedup, >20% deletion guard on reviewed notes, `_inbox/` review queue + `_log.jsonl` acceptance rate, MOCs + k-means clustering, `mocs/_salud.md` |
| **Phase 4 · Harness & Evals** | `skills.py`, `policy.py`, `harness.py`, `judge.py`, `skills/*/SKILL.md`, `evals/` | Multi-MCP client harness, progressive skill disclosure, SHA-256 tool pinning (rug pull + tool poisoning defense), 8-class adversarial security suite, living retrieval & organization evals |

---

## CLI Reference

```bash
uv run rva research "<question>" --corpus personal --mode workflow|agent [--deep-study --blocks 5]
uv run rva study-pack "<course-or-subject>" --corpus personal --topic algebra-lineal [--source notes.pdf] [--blocks 5]
uv run rva summarize <path.pdf|path.md|url> --corpus personal [--topic general] [--question "..."]
uv run rva ingest <path.pdf|path.md|url> --corpus personal
uv run rva index --corpus personal [--force-full]
uv run rva search "<query>" --corpus personal [--mode hybrid|fts|vec] [--rerank]
uv run rva query <incident|rfc|adr|initiative> --corpus work --filters '{...}'
uv run rva grep "<regex>" --corpus cpts
uv run rva mcp --corpus personal --toolset read|organizer [--transport stdio|streamable-http]
uv run rva organize --corpus personal [--mocs] [--dedup] [--cluster 3] [--consolidate sources/foo.md]
uv run rva review --corpus personal [--stats]
uv run rva doctor --corpus personal
uv run rva chat "<prompt>" --corpus personal
uv run rva eval add-failure "<query>" --expected "path/to/note.md#Heading"
```

---

## Testing, Linting & Adversarial Security Suite

```bash
# Start PostgreSQL + pgvector for DB integration & retrieval eval tests
docker compose up -d postgres

uv run ruff check src tests evals sandbox.py
uv run pytest -v
```

In GitHub Actions (`.github/workflows/ci.yml`), `pgvector/pgvector:pg17` runs as a service container so the full unit, PostgreSQL + `pgvector` integration, MCP `stdio`, adversarial security, and retrieval eval suites execute end-to-end on every push and PR.

## License

[MIT](./LICENSE)
