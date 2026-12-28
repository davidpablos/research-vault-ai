---
title: "ADR-0006: Embeddings ONNX en CPU sin PyTorch (fastembed) y evals vivas con gate en CI"
date: 2026-12-28
updated: 2026-12-28
topic: "rag"
doc_type: "adr"
status: "active"
reviewed: true
provenance: "own"
trust: "trusted"
rfc_id: "ADR-0006"
decision_status: "accepted"
owners: ["dpablos"]
services: ["rva-embeddings", "rva-evals"]
decided_at: 2026-12-28
tags: [adr, embeddings, onnx, evals, ci, licencias]
---

# ADR-0006: Embeddings ONNX en CPU sin PyTorch (`fastembed`) y evals vivas con gate en CI

## Contexto

El plano de consulta (`index`, `search`, `mcp`) debe funcionar 100 % en local en CPU, sin API keys, con imágenes Docker ligeras y con modelos cuya licencia permita uso comercial en el trabajo. Además, cualquier cambio en el chunker, embeddings o búsqueda debe medirse contra regresiones reales.

## Decisión

1. **Stack de embeddings ONNX sin PyTorch (`src/rva/embeddings.py`):**
   - `fastembed` sobre `onnxruntime` en CPU (verificado en CI con `uv tree | grep -qi torch`).
   - Modelo principal: **`intfloat/multilingual-e5-small`** (384 dimensiones, licencia **MIT**, registrado vía `TextEmbedding.add_custom_model` con prefijos `"passage: "` y `"query: "`).
   - Alternativa bilingüe soportada: `jinaai/jina-embeddings-v2-base-es` (Apache-2.0).
   - Reranker opcional de segunda etapa (Módulo 4.1): **`BAAI/bge-reranker-v2-m3`** (licencia **Apache-2.0**, apta para uso comercial en el trabajo). Se prohíbe expresamente `jina-reranker-v2-base-multilingual` por su licencia no comercial CC-BY-NC-4.0.
2. **Evals vivas + gate en CI (`evals/`):**
   - Métricas implementadas desde cero (`evals/metrics.py`): `Recall@5`, `Recall@10`, `MRR`, precisión/recall/F1 y tasa de abstención.
   - `rva eval add-failure` convierte cada fallo real en un caso permanente en `evals/retrieval.jsonl`.
   - `evals/test_retrieval.py` corre en GitHub Actions contra `pgvector/pgvector:pg17` usando un embedder determinista de hash (`HashEmbeddingProvider`) para ejecutar el gate de regresión en segundos sin descargas de HuggingFace ni gasto de API.

## Alternativas consideradas

- **`sentence-transformers` + PyTorch en el runtime principal:** descartado por añadir ~2 GB de dependencias innecesarias en inferencia CPU (solo se usará en un entorno aparte si se aborda el fine-tuning opcional del Módulo 4.5).
- **Embeddings vía API remota (OpenAI/Gemini):** descartado para cumplir el requisito de plano de consulta 100 % offline y sin enviar notas privadas a APIs externas.

## Consecuencias

- **Positivas:** instalación rápida (~2 s con `uv`), licencias 100 % compatibles con el trabajo, privacidad total en el plano de consulta y detección automática de regresiones en cada push/PR.
- **Negativas:** la calidad semántica de `multilingual-e5-small` es inferior a modelos gigantes, mitigada mediante búsqueda híbrida (`tsvector` + `pg_trgm` + RRF) y reranker opcional `bge-reranker-v2-m3`.
