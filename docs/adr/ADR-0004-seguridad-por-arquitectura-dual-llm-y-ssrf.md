---
title: "ADR-0004: Seguridad por arquitectura — anti-SSRF con IP pineada, Dual LLM y pinning de tools MCP"
date: 2026-12-28
updated: 2026-12-28
topic: "security"
doc_type: "adr"
status: "active"
reviewed: true
provenance: "own"
trust: "trusted"
rfc_id: "ADR-0004"
decision_status: "accepted"
owners: ["dpablos"]
services: ["rva-fetcher", "rva-agent", "rva-policy", "rva-mcp"]
decided_at: 2026-12-28
tags: [adr, seguridad, ssrf, prompt-injection, mcp]
---

# ADR-0004: Seguridad por arquitectura — anti-SSRF con IP pineada, Dual LLM y pinning de tools MCP

## Contexto

Un agente que descarga webs/PDFs externos, los almacena en un corpus RAG y más tarde expone ese corpus vía MCP a un asistente con tools (Copilot o `rva chat`) reúne la *lethal trifecta* (acceso a datos privados + contenido externo no confiable + capacidad de actuar). Pedirle al modelo en el prompt que "ignore inyecciones" no constituye una defensa de seguridad.

## Decisión

Aplicar controles **deterministas y arquitectónicos** en cada frontera:

1. **Fetcher anti-SSRF con IP pineada (`src/rva/fetcher.py`):**
   - Allowlist estricta de esquemas (`http`, `https`) y puertos (`80`, `443`).
   - Validación de todas las IPs resueltas (`is_global`), bloqueando explícitamente loopback, privadas, link-local, `::ffff:127.0.0.1`, NAT64 (`64:ff9b::/96`) y 6to4 (`2002::/16`).
   - Transporte personalizado `PinnedIPTransport` que conecta directamente a la IP ya validada enviando `Host` y `sni_hostname` originales, eliminando el TOCTOU de *DNS rebinding*.
   - Redirects manuales (máx. 3 saltos) revalidando cada `Location`, límite de 2 MiB en streaming y allowlist de `Content-Type`.
2. **Patrón Dual LLM / Subagente lector cuarentenado (`src/rva/agent.py`):**
   - `ReaderSubagent` tiene **cero tools** y no mantiene historial; solo devuelve `SourceAnalysis` validado por esquema con límites de longitud y bandera `injection_suspected` (reforzada por heurísticas deterministas).
   - El agente padre nunca ve HTML o texto crudo; toda fuente sospechosa queda excluida del RAG.
3. **Verificación determinista de citas y anti-exfiltración (`src/rva/verify.py`):**
   - Cada `verbatim_quote` se verifica en local contra `sources/<slug>.md`, las URLs se restringen a fuentes realmente descargadas y se neutralizan imágenes Markdown externas (`![](https://...)`).
4. **Mitigación de inyección diferida en RAG (`src/rva/search.py`):**
   - Todo chunk con `trust: untrusted` se envuelve en `<untrusted_content>` y se etiqueta con `[CONTENIDO NO CONFIABLE]` al servirse por MCP.
5. **Defensa del cliente MCP (`src/rva/policy.py`, `src/rva/mcp_server.py`):**
   - Política cliente `auto | ask | deny` en `policy.toml` (las `ToolAnnotations` de servidores no confiables nunca elevan permisos).
   - Pin SHA-256 de `(name, description, inputSchema)` para detectar *rug pulls* y detección de *tool poisoning* en descripciones.
   - En transporte `streamable-http`: enlace a `127.0.0.1`, validación de cabecera `Origin` (anti-DNS-rebinding) y token Bearer local.

## Alternativas consideradas

- **Delegar el fetch en servicios externos (Jina Reader / Tavily Extract) por defecto:** descartado por fuga de privacidad (enviar URLs de CPTS o internas a terceros) y pérdida del control anti-SSRF local.
- **Confiar en `ToolAnnotations` del servidor MCP:** descartado conforme a la especificación MCP Security Best Practices.

## Consecuencias

- **Positivas:** las 8 clases de ataque del Módulo 4.2 están cubiertas por tests reproducibles en `evals/adversarial/test_security.py`.
- **Negativas:** mayor rigor en el alta de nuevas tools MCP (requieren aprobación y pin) y rechazo de páginas con bloqueos JS/captcha.
