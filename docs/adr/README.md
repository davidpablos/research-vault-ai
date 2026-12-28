# Architecture Decision Records (ADRs)

Registro de decisiones de arquitectura de `research-vault-ai`, siguiendo el formato ligero de Michael Nygard y el contrato de metadatos `doc_type: adr` del propio proyecto (por lo que estos mismos ADRs se pueden indexar y consultar con `rva query adr`).

| ID | Título | Estado | Fecha |
| :--- | :--- | :---: | :---: |
| [ADR-0001](./ADR-0001-sin-frameworks-magicos.md) | Cero frameworks mágicos de agentes: SDK oficial + bucle propio | `accepted` | 2026-12-28 |
| [ADR-0002](./ADR-0002-markdown-verdad-y-postgresql-pgvector.md) | Markdown como fuente de verdad e índice derivado en Docker + PostgreSQL + `pgvector` | `accepted` | 2026-12-28 |
| [ADR-0003](./ADR-0003-logica-ia-en-agent-skills-portables.md) | Lógica de IA portable en Agent Skills (`SKILL.md`) y Python solo para lo determinista | `accepted` | 2026-12-28 |
| [ADR-0004](./ADR-0004-seguridad-por-arquitectura-dual-llm-y-ssrf.md) | Seguridad por arquitectura: anti-SSRF con IP pineada, Dual LLM y pinning de tools MCP | `accepted` | 2026-12-28 |
| [ADR-0005](./ADR-0005-human-in-the-loop-y-aislamiento-multi-corpus.md) | Human-in-the-loop (`_inbox/`), separación de toolsets MCP y aislamiento multi-corpus | `accepted` | 2026-12-28 |
| [ADR-0006](./ADR-0006-embeddings-onnx-sin-pytorch-y-evals-vivas.md) | Embeddings ONNX en CPU sin PyTorch (`fastembed`) y evals vivas con gate en CI | `accepted` | 2026-12-28 |
