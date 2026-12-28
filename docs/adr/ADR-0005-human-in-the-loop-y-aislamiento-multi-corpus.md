---
title: "ADR-0005: Human-in-the-loop (_inbox/), separación de toolsets MCP y aislamiento multi-corpus"
date: 2026-12-28
updated: 2026-12-28
topic: "architecture"
doc_type: "adr"
status: "active"
reviewed: true
provenance: "own"
trust: "trusted"
rfc_id: "ADR-0005"
decision_status: "accepted"
owners: ["dpablos"]
services: ["rva-organizer", "rva-review", "rva-mcp"]
decided_at: 2026-12-28
tags: [adr, hitl, organizador, mcp, aislamiento]
---

# ADR-0005: Human-in-the-loop (`_inbox/`), separación de toolsets MCP y aislamiento multi-corpus

## Contexto

Sin curación ni control de escritura, un sistema de IA que consolida notas tiende a degradar el corpus con resúmenes duplicados, alucinaciones propagadas o borrados accidentales de notas propias. Además, los vaults `personal`, `cpts` y `work` tienen niveles de sensibilidad distintos y nunca deben mezclarse.

## Decisión

1. **La IA propone, el humano aprueba:**
   - Todo contenido generado o importado nace con `status: draft` y `reviewed: false`.
   - El organizador y las tools de escritura MCP **solo escriben propuestas en `<write_root>/_inbox/`**, nunca modifican notas `active` ni `read_roots`.
   - **Guardia de borrado:** si una propuesta elimina >20 % de una nota con `reviewed: true`, se marca automáticamente como `destructive: true`.
   - `rva review` muestra diffs en color, aplica cambios pasando `reviewed: true` y registra cada decisión en `_inbox/_log.jsonl` para medir la tasa de aceptación real y convertir rechazos en casos de evaluación.
2. **Separación de privilegios en MCP:**
   - `--toolset read` (solo lectura, auto-aprobable en Copilot).
   - `--toolset organizer` (`propose_note`, `propose_update`, `propose_status_change`, confirmación explícita siempre).
3. **Aislamiento multi-corpus estricto:**
   - Un proceso MCP por perfil (`--corpus personal`, `--corpus cpts`, `--corpus work`).
   - En PostgreSQL, cada tabla y cada consulta filtra obligatoriamente por `corpus = %s`.
   - En `corpora.toml`, `read_roots` se indexan en el sitio sin escritura (y en Docker se montan `:ro`).

## Alternativas consideradas

- **Edición automática directa en `topics/`:** descartada por riesgo de degradación silenciosa del corpus y pérdida de confianza del usuario.
- **Un único servidor MCP con lectura + escritura combinadas:** descartado porque obliga al cliente a aprobar el servidor entero con permisos amplios.

## Consecuencias

- **Positivas:** cero riesgo de sobrescribir notas propias, auditoría completa en `_log.jsonl` y adopción directa en el trabajo sin miedo a corromper documentación compartida.
- **Negativas:** requiere unos minutos periódicos en `rva review` (o en Obsidian Bases con `templates/Revision.base`) para aprobar propuestas pendientes.
