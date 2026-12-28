---
name: extract-record-metadata
description: Extracts strictly typed frontmatter metadata for incident postmortems, RFCs, ADRs, and initiatives so they can be queried via query_records.
---

# Extract Record Metadata

## Purpose
Transform unstructured postmortems, RFCs, ADRs, or initiative specs into structured frontmatter records (`incident`, `rfc`, `adr`, `initiative`).

## Required Fields by `doc_type`
- **`incident`**: `incident_id`, `services[]`, `severity` (`sev0`..`sev4` or `critical|high|medium|low`), `started_at`, `resolved_at` (`>= started_at`), `root_cause_category`, `root_cause_summary`, `action_items[]`, `related_rfcs[]`.
- **`rfc` / `adr`**: `rfc_id`, `decision_status` (`proposed|accepted|rejected|superseded`), `owners[]`, `services[]`, `decided_at`.
- **`initiative`**: `initiative_id`, `owners[]`, `services[]`, `phase`, `target_date`, `related_rfcs[]`.

## Rules
1. Never invent IDs, timestamps, or owners that are absent in the text; leave optional fields null/empty.
2. Normalize service and technique names against the corpus entity catalog (`catalog/<corpus>.yaml`).
3. Verify `resolved_at >= started_at` for incidents.
4. Never include secrets, tokens, or PII in extracted fields.
