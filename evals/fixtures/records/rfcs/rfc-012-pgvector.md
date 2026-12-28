---
title: "RFC-012: Migración del índice RAG a PostgreSQL con pgvector"
date: 2026-12-15
updated: 2026-12-20
topic: "architecture"
doc_type: "rfc"
status: "active"
reviewed: true
provenance: "own"
trust: "trusted"
rfc_id: "RFC-012"
decision_status: "accepted"
owners: ["dpablos"]
services: ["svc-pricing-api", "platform-postgres"]
decided_at: 2026-12-18
tags: [rfc, pgvector, docker]
---

# RFC-012: Migración del índice RAG a PostgreSQL con pgvector

## Decisión

Adoptar `pgvector/pgvector:pg17` en Docker con índice HNSW (`vector_cosine_ops`) y búsqueda léxica `tsvector` + `pg_trgm`, sustituyendo el diseño legacy de [[rfc-004-legacy-sqlite|RFC-004]].
