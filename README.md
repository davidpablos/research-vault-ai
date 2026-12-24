# research-vault-ai

Incremental Python infrastructure to **research, organize, and query technical knowledge** from first principles (no magic agent frameworks):

- **Plane 1 — Acquisition:** parallel workflow and research agent with an isolated tool-less reader subagent, IP-pinned anti-SSRF fetcher, and deterministic citation verifier.
- **Plane 2 — Organization:** consolidation into topic notes, 3-tier deduplication (exact hash, MinHash/LSH, semantic), contradiction & `superseded` detection, structured metadata extraction, and human-in-the-loop review (`_inbox/`).
- **Plane 3 — Query (100% offline):** local CPU hybrid RAG (`SQLite FTS5` + `fastembed` ONNX + `RRF`), structured record queries, `grep_corpus`, and a **FastMCP** server.
- **Plane 4 — Portable orchestration:** AI logic packaged as **Agent Skills (`SKILL.md`)** and a minimal MCP client harness with client-side permission policies.

Markdown is the source of truth; the SQLite index is a rebuildable derivative.

## Roadmap

- [ ] **Phase 0:** Fundamentals and raw LLM API (`sandbox.py`)
- [ ] **Phase 1:** Research agent, workflows, and safe ingestion
- [ ] **Phase 2:** Local hybrid RAG engine, MCP server, and living evals
- [ ] **Phase 3:** Knowledge organizer (consolidation, dedup, lifecycle, and review)
- [ ] **Phase 4:** Mini-harness, Agent Skills, and optional modules

## Quickstart

Requirements: Python 3.12+ managed by [`uv`](https://docs.astral.sh/uv/) (keeps the host Python completely clean) and optionally Docker or rootless Podman for OS-level sandboxing.

```bash
cp .env.example .env
cp corpora.toml.example corpora.toml
uv sync
uv run pytest
```

### Sandboxed execution (Docker / Podman)

No external database containers are required (`SQLite FTS5` + `fastembed` run embedded), but the included `Dockerfile` lets you run the app isolated from the host:

- **Offline plane (`index` / MCP server):** run with `--network=none` and mount `read_roots` as `:ro` so the process has zero network access and cannot see the rest of `$HOME`.
- **Online plane (`research`):** mount only the active profile's `write_root` and pass API keys via `--env-file .env`.

```bash
docker build -t research-vault-ai .
docker run --rm --network=none research-vault-ai -c "import rva; print(rva.__version__)"
```

## Evaluation Results

Living results table updated at the end of each phase:

| Date | Phase | Docs | Cases | Variant | Recall@5 | MRR | Abstention | Notes |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| — | F2 | — | — | `fts` | — | — | — | Pending |
| — | F2 | — | — | `vec` | — | — | — | Pending |
| — | F2 | — | — | `hybrid` | — | — | — | Pending |
| — | F2 | — | — | `agentic_grep` | — | — | — | Pending |

## License

[MIT](./LICENSE)
