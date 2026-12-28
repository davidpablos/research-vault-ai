---
name: doc-consistency-check
description: Compares a newly ingested document or RFC against existing active corpus notes to detect contradictions, refinements, and superseded documents.
---

# Document Consistency & Lifecycle Check

## Purpose
Prevent silent knowledge rot by spotting contradictions and lifecycle transitions (`superseded` + `superseded_by`) whenever new knowledge enters the corpus.

## Classification
For each substantive overlap between the new document and an active existing document, classify as:
- `contradiction`: both documents make incompatible technical claims with no explicit replacement. Propose adding an entry to `## Contradicciones y dudas abiertas`.
- `update`: the new document explicitly replaces or deprecates an older RFC, ADR, PEP, or procedure. Propose `status: superseded` and `superseded_by: "[[new-doc]]"` via `propose_status_change`.
- `refinement`: compatible extra detail or edge case that enriches the existing topic.

## Rules
- Never auto-apply status changes; always route through `_inbox/` for human review.
- Quote both the existing claim and the new claim explicitly.
