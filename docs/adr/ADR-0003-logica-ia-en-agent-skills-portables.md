---
title: "ADR-0003: Lógica de IA portable en Agent Skills (SKILL.md) y Python solo para lo determinista"
date: 2026-12-28
updated: 2026-12-28
topic: "architecture"
doc_type: "adr"
status: "active"
reviewed: true
provenance: "own"
trust: "trusted"
rfc_id: "ADR-0003"
decision_status: "accepted"
owners: ["dpablos"]
services: ["rva-skills", "rva-organizer", "rva-harness"]
decided_at: 2026-12-28
tags: [adr, skills, portabilidad, copilot]
---

# ADR-0003: Lógica de IA portable en Agent Skills (`SKILL.md`) y Python solo para lo determinista

## Contexto

En casa el sistema corre con una API key personal (`GEMINI_API_KEY` u Ollama), pero en el trabajo el modelo lo provee el host aprobado (VS Code Copilot) y no se puede usar una API key personal. Si las instrucciones de consolidación, extracción de metadatos o revisión de consistencia vivieran incrustadas en cadenas Python, habría que duplicarlas al llevar el motor al trabajo.

## Decisión

- Empaquetar toda la lógica de instrucciones de IA como **Agent Skills portables** en `skills/<nombre>/SKILL.md` siguiendo la especificación abierta `agentskills.io` (frontmatter YAML `name` + `description` + cuerpo Markdown + `references/` opcional).
- Implementar **progressive disclosure** en `src/rva/skills.py` y `src/rva/harness.py`: al iniciar solo se inyectan `name` y `description` (~50 tokens/skill) y el cuerpo completo se carga bajo demanda mediante la tool `load_skill(name)`.
- Reservar Python exclusivamente para lo determinista (chunking, indexación, SQL parametrizado, validación Pydantic, verificación de citas, anti-SSRF, MinHash/LSH, política de permisos y orquestación).

## Alternativas consideradas

- **Prompts hardcodeados en Python:** descartado porque rompe la portabilidad hacia VS Code Copilot y dificulta versionar o iterar instrucciones sin tocar código.

## Consecuencias

- **Positivas:** los mismos 8 Skills (`source-reader`, `research-brief`, `consolidate-topic`, `extract-record-metadata`, `doc-consistency-check`, `math-study-companion`, `cpts-playbook-assistant`, `import-incident`) funcionan igual en `rva` y en Copilot Chat.
- **Negativas:** exige disciplina para mantener contratos sincronizados entre el texto del `SKILL.md` y los esquemas Pydantic (`src/rva/schemas.py`).
