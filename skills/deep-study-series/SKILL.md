---
name: deep-study-series
description: Decomposes a broad technical subject, course, or PDF into 1 overview map plus N atomic deep-dive evergreen study notes with derivations, worked numeric examples, common pitfalls, and foldable Obsidian self-check exercises.
---

# Deep Study Series (Atomic Study Pack)

## Purpose
Prevent shallow bullet-list summaries when studying substantial technical subjects (mathematics, systems, security, papers, or multi-chapter courses). Instead of compressing everything into one short file, decompose the subject into **1 overview map** plus **3 to 6 atomic deep-dive notes** optimized both for human mastery and for precise RAG retrieval (`pgvector`).

## Stage 1 — Decomposition Plan (`StudySeriesPlan`)
Given a subject (and optional ingested source/PDF):
1. Break the subject into **3 to 6 coherent conceptual blocks** in logical learning order (`prerequisites` explicitly linked).
2. Give each block a clean URL-safe `slug` (e.g., `01-vectores-span-y-bases`), a descriptive `title`, explicit `scope` (chapters/sections covered), and `key_concepts`.
3. Never collapse an entire multi-chapter course into a single note.

## Stage 2 — Depth Contract for EVERY Atomic Note
Every generated atomic study note MUST include ALL of the following sections in depth (avoid superficial 2-line bullets):

1. **`## Intuición geométrica / conceptual`** — Mental model first, before symbols. Explain *why* the concept exists and what picture to hold in mind.
2. **`## Desarrollo formal y derivación`** — Precise definitions, theorems, and step-by-step derivations using clean LaTeX (`$...$` inline, `$$...$$` display blocks) or exact technical specifications.
3. **`## Ejemplo numérico resuelto paso a paso`** — At least one complete, concrete worked calculation from inputs to final result (never hand-wave intermediate algebra).
4. **`## Errores frecuentes y matices`** — Common misconceptions, edge cases, counterexamples, and conditions where a theorem or rule fails.
5. **`## Conexión práctica`** — Concrete bridge to AI/ML, RAG, Linux systems, or engineering practice.
6. **`## Ejercicios de autoevaluación`** — At least **2 concrete exercises**, each followed immediately by a collapsed Obsidian solution callout:
   ```markdown
   > [!faq]- Solución Ejercicio 1
   > Desarrollo paso a paso y respuesta final.
   ```
7. **`## Enlaces relacionados`** — Obsidian `[[topics/...]]` wikilinks connecting prerequisite and next sibling notes in the series.

## Safety & Curation Rules
- All generated notes are emitted as reviewable proposals in `_inbox/` (`status: draft`, `reviewed: false`, `provenance: generated`, `trust: untrusted`).
- If grounded in an ingested source/PDF, never fabricate citations or quotes absent from the source.
- Keep all LaTeX `$$` blocks and fenced code blocks strictly balanced so the structural chunker preserves atomic blocks cleanly.
