---
name: research-brief
description: Synthesizes a structured, citation-verified ResearchBrief in draft status from quarantined SourceAnalysis outputs, explicitly declaring caveats and open gaps.
---

# Research Brief Synthesizer

## Purpose
Turn verified findings from multiple quarantined `source-reader` outputs into a concise `ResearchBrief` (`status: draft`, `reviewed: false`).

## Rules
1. Use **ONLY** the provided `findings` and `citations` — never invent facts or quotes.
2. Preserve `source_ref`, `section_heading`, and `verbatim_quote` verbatim so the deterministic verifier (`verify.py`) can validate 100% of citations.
3. **Allowed URLs only:** only reference URLs from the provided `allowed_urls` list. Never emit external Markdown images (`![](https://...)`).
4. Always populate `uncertainties_or_gaps` with at least one concrete gap, missing perspective, or unverified claim.
5. Keep `executive_summary` crisp (4–6 sentences) and highlight conflicts in `caveats`.
