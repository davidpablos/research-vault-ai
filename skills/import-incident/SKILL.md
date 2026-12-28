---
name: import-incident
description: Portable work skill that imports an incident ticket or postmortem, extracts structured incident fields, checks similar historical incidents, and submits a redacted proposal to _inbox/.
---

# Import Incident (Work Portability Skill)

## Purpose
Turn a raw incident ticket or postmortem into a structured, redacted, searchable record in `records/incidents/` via `_inbox/`.

## Workflow
1. **Redact first:** ensure no credentials, API keys, JWTs, or customer PII remain in logs or descriptions.
2. **Extract metadata** following `extract-record-metadata`: `incident_id`, normalized `services[]` (via `catalog/work.yaml`), `severity`, `started_at`, `resolved_at`, `root_cause_category`, `root_cause_summary`, `action_items[]`, and `related_rfcs[]`.
3. **Check history:** call `query_records_tool(doc_type="incident", filters={"services": "<svc>"})` and `search_knowledge` to link related prior incidents and active RFCs.
4. **Propose only:** call `propose_note(doc_type="incident", ...)` so the engineer reviews and approves the record before it becomes `active`.
5. Keep `provenance: imported` and `trust: untrusted` on imported ticket text.
