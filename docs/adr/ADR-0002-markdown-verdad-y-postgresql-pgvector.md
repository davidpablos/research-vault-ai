---
title: "ADR-0002: Markdown como fuente de verdad e índice derivado en Docker + PostgreSQL + pgvector"
date: 2026-12-28
updated: 2026-12-28
topic: "architecture"
doc_type: "adr"
status: "active"
reviewed: true
provenance: "own"
trust: "trusted"
rfc_id: "ADR-0002"
decision_status: "accepted"
owners: ["dpablos"]
services: ["platform-postgres", "rva-index", "rva-search"]
decided_at: 2026-12-28
tags: [adr, postgresql, pgvector, docker, rag]
---

# ADR-0002: Markdown como fuente de verdad e índice derivado en Docker + PostgreSQL + `pgvector`

## Contexto

El plan inicial (v2) contemplaba SQLite FTS5 + vectores en NumPy embebido para evitar servicios externos. Sin embargo, para alinear la arquitectura con entornos productivos y preparar consultas complejas sobre miles de documentos, metadatos estructurados (`incident`, `rfc`, `initiative`) y búsquedas vectoriales escalables, conviene usar un motor estándar de industria en contenedor sin perder la portabilidad de las notas.

## Decisión

1. **Markdown en Obsidian sigue siendo la única fuente de verdad.** Todo lo almacenado en base de datos es un índice derivado y reconstruible (`rva index --force-full`).
2. **Almacenamiento único en Docker + PostgreSQL 17 + `pgvector` (`pgvector/pgvector:pg17`):**
   - **Búsqueda vectorial:** columna `vector(384)` con índice HNSW (`vector_cosine_ops`) y distancia coseno `<=>`.
   - **Búsqueda léxica:** `tsvector` almacenado y ponderado (`A` para `heading_path`, `B` para `indexed_text`) con `build_safe_or_tsquery` (lexemas seguros sin stopwords + variantes sin acentos unidos por `|`), combinado con `pg_trgm` (`word_similarity`) e `ILIKE` escapado para flags técnicos exactos (`-sV`, `compress=zstd:3`).
   - **Fusión:** Reciprocal Rank Fusion (`k=60`) transparente y auditable en Python (`src/rva/search.py`).
   - **Consultas estructuradas (`query_records`):** columna `JSONB fields` con índice GIN y consultas 100 % parametrizadas validadas contra una allowlist estricta por `doc_type` (el LLM nunca escribe SQL).
   - **Versionado del índice:** tabla `rva_meta` con `schema_version`, `embed_model`, `embed_model_revision` y `chunker_version`; cualquier cambio dispara reindexado completo automático.
   - **Aislamiento de red:** el puerto 5432 se enlaza únicamente a `127.0.0.1` y el servicio `rva-offline` se conecta solo a la red Docker `rva_internal` (`internal: true`, sin salida a internet).
3. **Sin fallback dual de SQLite:** se elimina SQLite para evitar divergencias entre entorno de tests y producción; tanto el desarrollo local (`docker compose up -d postgres`) como CI (`.github/workflows/ci.yml` con servicio `pgvector/pgvector:pg17`) validan el código real contra PostgreSQL.

## Alternativas consideradas

- **SQLite FTS5 + NumPy en memoria:** descartado como backend final porque no ofrece índice ANN nativo (HNSW), ni `JSONB` con GIN, ni concurrencia multi-proceso limpia entre indexador y varios clientes MCP.
- **Bases vectoriales dedicadas (Qdrant, Chroma, Milvus):** descartadas para no duplicar infraestructura; PostgreSQL resuelve en un único servicio ACID búsqueda vectorial, texto completo, trigramas y metadatos estructurados.

## Consecuencias

- **Positivas:** arquitectura fiel a producción, consultas híbridas + JSONB en un solo motor, CI verificando SQL/HNSW/trigramas reales.
- **Negativas:** requiere tener Docker en ejecución para `rva index`, `rva search`, `rva mcp` y los tests de integración con BD.
