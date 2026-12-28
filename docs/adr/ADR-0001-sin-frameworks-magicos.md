---
title: "ADR-0001: Cero frameworks mágicos de agentes — SDK oficial + bucle propio"
date: 2026-12-28
updated: 2026-12-28
topic: "architecture"
doc_type: "adr"
status: "active"
reviewed: true
provenance: "own"
trust: "trusted"
rfc_id: "ADR-0001"
decision_status: "accepted"
owners: ["dpablos"]
services: ["rva-llm", "rva-agent", "rva-harness"]
decided_at: 2026-12-28
tags: [adr, llm, agents, arquitectura]
---

# ADR-0001: Cero frameworks mágicos de agentes — SDK oficial + bucle propio

## Contexto

El proyecto tiene un doble objetivo: (1) aprender AI Engineering desde primeros principios sin capas opacas, y (2) construir una herramienta fiable y fácil de portar al entorno laboral. Frameworks como LangChain, LlamaIndex o CrewAI ocultan el manejo de `tool_use` / `function_call`, la caché de contexto, las trazas de coste y las fronteras de seguridad, además de introducir árboles de dependencias pesados y cambios frecuentes de API.

## Decisión

- Usar directamente el SDK oficial **`google-genai`** envuelto en un cliente mínimo (`src/rva/llm.py`) con backoff exponencial + jitter, salidas estructuradas validadas con Pydantic v2 y telemetría JSONL alineada con OpenTelemetry GenAI (`src/rva/telemetry.py`).
- Implementar a mano un único bucle agéntico genérico (`src/rva/agent.py`) con registro de tools, condiciones de parada obligatorias (`max_steps`, `max_wall_time_s`, `max_cost_eur`) y síntesis parcial al alcanzar un límite.
- Reutilizar ese mismo `AgentLoop` sin reescribirlo en el Mini-Harness de Fase 4 (`src/rva/harness.py`), añadiendo cliente MCP, carga progresiva de Skills, política de permisos y compactación.
- Añadir un segundo adaptador OpenAI-compatible (`OpenAICompatClient`) para modelos locales (Ollama) o endpoints corporativos sin contaminar la lógica de negocio.

## Alternativas consideradas

- **LangChain / LangGraph / CrewAI:** descartados para el núcleo porque ocultan el control del contexto, el prompt caching y la política de permisos, y complican el testing determinista. (Quedan opcionalmente para la comparativa final del Módulo 4.8.)

## Consecuencias

- **Positivas:** control total sobre prompts, caché, errores, seguridad y tests offline con fakes deterministas (<2 s).
- **Negativas:** toca mantener el adaptador de tool calling de cada proveedor explícitamente (~150 líneas por adaptador), coste asumible frente al aprendizaje y la transparencia ganados.
