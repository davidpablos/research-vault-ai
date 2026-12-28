---
name: consolidate-topic
description: Decides whether a new source or brief should create a new evergreen topic note, update an existing topic note, or remain a raw source, and drafts a reviewable proposal for _inbox/.
---

# Consolidate Topic (Evergreen Note Workflow)

## Purpose
Keep the knowledge base organized by consolidating incoming sources and briefs into evergreen topic notes (`topics/`) instead of letting raw summaries accumulate.

## Decision Criteria
Given a new document and up to 5 candidate existing `topics/` notes:
- `update_topic`: the new document adds durable facts, commands, formulas, or caveats to an existing topic note.
- `new_topic`: the concept is durable, self-contained, and not covered by any candidate.
- `keep_as_source`: the document is too narrow, ephemeral, or low-value to warrant a topic note.

## Evergreen Topic Template
When drafting or updating a topic note, follow this exact section structure:
- `## Resumen` (5–8 lines)
- `## Conceptos clave`
- `## Detalle` (every factual claim cited with `[^n]`)
- `## Comandos / fórmulas / configuraciones`
- `## Contradicciones y dudas abiertas`
- `## Historial` (`YYYY-MM-DD · cambio · fuente`)
- Footnotes: `[^n]: [[sources/slug#Sección]] — "cita literal"`

## Safety Invariants
- **Never** delete reviewed content silently. Preserve existing validated sections unless explicitly superseded; removing >20% of a `reviewed: true` note triggers the deletion guard.
- When running via MCP in Copilot, call `propose_note` or `propose_update` (writes strictly to `_inbox/`).
