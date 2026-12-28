# Manual de Uso — `research-vault-ai` (`rva`)

Guía práctica paso a paso para entender cómo funciona el sistema y usarlo en el día a día (PDFs, investigación web, Obsidian, PostgreSQL + `pgvector`, revisión humana y Copilot vía MCP).

> Si quieres entender el **porqué** de cada decisión técnica (por qué PostgreSQL + `pgvector`, por qué sin frameworks, cómo se bloquean SSRF y prompt injection), consulta los **[ADRs en `docs/adr/README.md`](./adr/README.md)**.

---

## 1. Cómo funciona en 60 segundos

`research-vault-ai` separa tu base de conocimiento en **cuatro planos** con una regla de oro: **tus archivos Markdown son siempre la fuente de verdad, y la IA nunca sobrescribe una nota revisada sin tu aprobación**.

```text
  [PDF / Web / Nota]
         │
         ▼  Plano 1 · Adquisición (`rva summarize` / `rva research` / `rva ingest`)
   sources/ + briefs/   (nacen en cuarentena: status=draft, reviewed=false, trust=untrusted)
         │
         ▼  Plano 2 · Organización (`rva organize` -> `_inbox/` -> `rva review`)
   topics/ + records/ + mocs/   (solo pasan a active + reviewed=true cuando tú apruebas el diff)
         │
         ▼  Plano 3 · Consulta 100% local (`rva index` -> PostgreSQL + pgvector)
   Búsqueda híbrida (tsvector + pg_trgm + HNSW + RRF) + query_records + MCP Server
         │
         ▼  Plano 4 · Asistentes (`rva chat` o VS Code Copilot + `skills/*/SKILL.md`)
   Respuestas con citas exactas `archivo#Sección (Lx-Ly)` y abstención si no existe evidencia
```

### Dónde guarda cada cosa
En tu `corpora.toml`, cada perfil (`personal`, `cpts`, `work`) está **aislado** y define dos rutas:
- **`read_roots`:** carpetas tuyas existentes (p. ej. `~/Obsidian/Personal/01-Sistemas`). `rva` las **lee e indexa en su sitio**, pero **nunca** las modifica.
- **`write_root`:** única carpeta donde `rva` puede crear archivos (`sources/`, `briefs/`, `topics/`, `records/`, `mocs/`, `_inbox/`).
- **Base de datos:** todo el índice (chunks, `tsvector`, embeddings `vector(384)` en HNSW y campos `JSONB`) vive en **PostgreSQL + `pgvector`** dentro de Docker, fuera de Obsidian. Si mañana borras el contenedor, `rva index` reconstruye todo desde tus Markdown.

---

## 2. Puesta en marcha (5 minutos)

### Requisitos previos
- Python 3.12+ gestionado con [`uv`](https://docs.astral.sh/uv/)
- Docker + Docker Compose (`sudo systemctl start docker` si el servicio está detenido)
- Para el Plano 1 (resumir PDFs, investigar web o consolidar con IA): una clave `GEMINI_API_KEY` (o un modelo local con Ollama). Para el Plano 3 (indexar, buscar y servidor MCP en Copilot): **no necesitas ninguna API key**.

### Pasos iniciales

```bash
# 1. Crear archivos de configuración locales (gitignored)
cp .env.example .env
cp corpora.toml.example corpora.toml
cp policy.toml.example policy.toml

# 2. Editar .env y poner tu GEMINI_API_KEY (y opcionalmente BRAVE_API_KEY o TAVILY_API_KEY para búsqueda web)
# 3. Revisar las rutas de tus vaults en corpora.toml

# 4. Arrancar PostgreSQL 17 + pgvector + pg_trgm (solo escuchando en 127.0.0.1:5432)
docker compose up -d postgres

# 5. Instalar dependencias Python (sin PyTorch)
uv sync
```

Comprueba que todo responde:

```bash
uv run rva --help
```

---

## 3. Recetas de uso diario

### Caso 1 · Pasar un PDF y extraer las ideas más importantes

Sí, puedes pasarle cualquier PDF (apuntes, papers, manuales, RFCs en PDF):

```bash
uv run rva summarize ~/Descargas/paper-pgvector.pdf \
  --corpus personal \
  --topic bases-de-datos \
  --question "Extrae las ideas más importantes, trade-offs y conclusiones prácticas"
```

**Qué hace exactamente por debajo:**
1. Extrae el texto página a página con `pypdf` (`## Página 1`, `## Página 2`, ...) y guarda el Markdown limpio en `<write_root>/sources/<slug>.md` en cuarentena (`status: draft`, `trust: untrusted`).
2. Pasa el texto al **subagente lector cuarentenado sin tools** (`skills/source-reader/SKILL.md`), que extrae hallazgos con **citas literales** y vigila si el PDF contiene intentos de *prompt injection*.
3. Sintetiza un resumen estructurado (`skills/research-brief/SKILL.md`) con **Resumen ejecutivo**, **Ideas clave citadas**, **Matices** e **Incertidumbres/huecos**.
4. **Verifica deterministamente** (`verify.py`) que cada cita literal existe de verdad en el texto extraído del PDF (mostrando el % de citas válidas).
5. Imprime el resultado en terminal y lo guarda como borrador en `<write_root>/briefs/YYYY-MM-DD-<slug>.md`.

> **Si solo quieres convertir el PDF a Markdown sin gastar LLM:**
> ```bash
> uv run rva ingest ~/Descargas/paper-pgvector.pdf --corpus personal --topic bases-de-datos
> ```
> Nota: si el PDF es un escaneo compuesto solo por imágenes sin capa de texto, te avisará claramente de que requiere OCR previo.

---

### Caso 2 · Investigar un tema en internet

Tienes dos modos (para comparar trazas, coste y calidad):

**Modo `workflow` (pasos fijos en paralelo — más rápido y barato):**
```bash
# Con búsqueda automática (requiere BRAVE_API_KEY o TAVILY_API_KEY en .env)
uv run rva research "Btrfs zstd compression levels NVMe" --corpus personal --topic linux --mode workflow

# O pasándole URLs concretas (no requiere clave de buscador, solo GEMINI_API_KEY)
uv run rva research "Btrfs zstd compression" \
  --corpus personal \
  --topic linux \
  --mode workflow \
  --url https://btrfs.readthedocs.io/en/latest/Compression.html
```

**Modo `agent` (bucle autónomo con `web_search` + `analyze_url` + límites de pasos/coste):**
```bash
uv run rva research "Kerberoasting RC4 vs AES256 detection" --corpus cpts --topic active-directory --mode agent
```

Cada ejecución guarda:
- Fuentes descargadas con anti-SSRF de IP pineada en `sources/` (`draft`, `untrusted`).
- Brief citado y verificado en `briefs/` (`draft`).
- Traza de latencia, tokens, % caché y coste en € en `traces/<fecha>_<run_id>.jsonl`.

---

### Caso 2b · Generar un pack de estudio profundo por bloques atómicos (`rva study-pack` o `rva research --deep-study`)

Cuando un tema es grande (un curso entero como *Essence of Linear Algebra* de 3Blue1Brown, un libro o unos apuntes largos en PDF), un solo resumen corto se queda insuficiente. Para eso existe el Skill **`skills/deep-study-series/SKILL.md`** y el comando **`rva study-pack`** (también activable con `--deep-study` en `rva research`):

```bash
# Directamente sobre un curso o tema (genera 1 mapa Mermaid + 5 notas atómicas en _inbox/)
uv run rva study-pack "Essence of Linear Algebra (3Blue1Brown)" \
  --corpus personal \
  --topic "álgebra lineal" \
  --doc-type math-note \
  --blocks 5

# O apoyado en un PDF o apuntes propios
uv run rva study-pack "Cálculo en varias variables" \
  --corpus personal \
  --topic cálculo \
  --source ~/Descargas/apuntes-calculo.pdf \
  --blocks 5

# O encadenado automáticamente al final de una investigación web
uv run rva research "Essence of Linear Algebra 3Blue1Brown" \
  --corpus personal --topic algebra-lineal --deep-study --blocks 5
```

**Qué garantiza por código (`src/rva/study.py`):**
- Normaliza automáticamente el `topic` usando `catalog/personal.yaml` (p. ej. `"álgebra lineal"` → `algebra-lineal`).
- Valida deterministamente (`validate_study_note_depth`) que cada nota atómica **no sea un resumen superficial**: comprueba longitud mínima y que existan secciones de **Intuición**, **Desarrollo formal/derivación**, **Ejemplo numérico resuelto paso a paso**, **Errores frecuentes**, **Ejercicios** y **soluciones plegables** (`> [!faq]- Solución`).
- Deja todas las propuestas en `_inbox/` para que las apruebes con `uv run rva review --corpus personal` y luego indexen en `pgvector`.

---

### Caso 3 · Indexar tus notas y buscar con RAG híbrido (PostgreSQL + `pgvector`)

Indexa incrementalmente tus `read_roots` + `write_root` (nunca indexa `_inbox/`, ni notas en `draft` en las búsquedas por defecto, ni fuentes con `injection_suspected: true`):

```bash
# 1. Indexar (la primera vez descarga el modelo ONNX multilingual-e5-small; las siguientes salta archivos sin cambios por SHA-256)
uv run rva index --corpus personal

# 2. Búsqueda híbrida (tsvector + pg_trgm + pgvector HNSW + RRF)
uv run rva search "cómo activar compress=zstd:3 en btrfs" --corpus personal

# Comparar modos (solo léxico, solo vectorial o híbrido con reranker cross-encoder)
uv run rva search "nmap -sV -sC" --corpus cpts --mode fts
uv run rva search "teorema espectral operadores autoadjuntos" --corpus personal --mode vec
uv run rva search "saturación pool postgres" --corpus work --mode hybrid --rerank

# Incluir notas obsoletas o superseded (saldrán con [AVISO: SUPERSEDED por ...])
uv run rva search "índice legacy" --corpus work --include-deprecated
```

**Consultas estructuradas sobre registros (`incident`, `rfc`, `adr`, `initiative`) y grep:**
```bash
# Consulta SQL parametrizada sobre JSONB (con allowlist estricta de campos)
uv run rva query incident --corpus work --filters '{"severity":"high","services":"svc-pricing-api"}'
uv run rva query incident --corpus work --group-by root_cause_category

# Grep literal/regex rápido (usa ripgrep si está instalado)
uv run rva grep "impacket-GetUserSPNs" --corpus cpts
```

---

### Caso 4 · Organizar el conocimiento y aprobar propuestas (Human-in-the-loop)

El organizador **nunca modifica directamente tus notas activas**: crea propuestas revisables en `<write_root>/_inbox/`.

```bash
# 1. Regenerar MOCs deterministas (mocs/) y detectar duplicados (SHA-256 + MinHash/LSH + semántico)
uv run rva organize --corpus personal

# 2. Consolidar una fuente o brief concreto en una nota evergreen de topics/ (usa LLM + guardia de borrado >20%)
uv run rva organize --corpus personal --consolidate briefs/2026-12-28-paper-pgvector.md

# 3. Sugerir clusters de temas nuevos (k-means sobre embeddings promedio de PostgreSQL)
uv run rva organize --corpus personal --no-mocs --no-dedup --cluster 4

# 4. Revisar propuestas en terminal con diff a color: [a]ceptar / [e]ditar / [r]echazar / [s]altar
uv run rva review --corpus personal

# Ver tu tasa de aceptación en producción (_inbox/_log.jsonl)
uv run rva review --corpus personal --stats

# 5. Reindexar tras aprobar cambios
uv run rva index --corpus personal
```

**Auditoría de salud del vault (`mocs/_salud.md`):**
```bash
uv run rva doctor --corpus personal
```
Detecta wikilinks rotos, notas huérfanas, frontmatter inválido, `superseded_by` rotos, notas activas antiguas, propuestas en `_inbox/` con más de 14 días y desajustes del índice.

Además, puedes copiar `templates/Revision.base` y `templates/Salud.base` a tu vault de Obsidian para ver la cola de revisión y salud directamente con **Obsidian Bases**.

---

### Caso 5 · Conectar tus vaults a VS Code Copilot (MCP)

1. Copia `.vscode/mcp.json.example` a `.vscode/mcp.json` en tu workspace.
2. Ajusta el perfil (`personal`, `cpts` o `work`). Cada perfil se ejecuta como un proceso MCP aislado:
   - **`--toolset read`** (auto-aprobable): `list_topics`, `search_knowledge`, `read_source`, `query_records_tool`, `grep_corpus`, más resources (`vault://index/topics`, `vault://docs/{rel_path}`) y el prompt `synthesize_with_citations`.
   - **`--toolset organizer`** (pide confirmación siempre): `propose_note`, `propose_update`, `propose_status_change` (solo escriben en `_inbox/`).
3. En Copilot Chat puedes combinar el servidor MCP con los Skills de `skills/*/SKILL.md` (por ejemplo: *"Usa `consolidate-topic` para consolidar esta fuente"* o *"Usa `cpts-playbook-assistant` para buscar cómo hacer Kerberoasting en mis notas"*).

**Modo Streamable HTTP local autenticado (opcional):**
```bash
# Requiere RVA_MCP_BEARER_TOKEN en .env; valida cabecera Origin + Bearer token
uv run rva mcp --corpus personal --toolset read --transport streamable-http --host 127.0.0.1 --port 8765
```

---

### Caso 6 · Usar tu propio Mini-Harness en terminal (`rva chat`)

Ejecuta tu propio "Copilot mínimo" conectado al servidor MCP local, con carga progresiva de Skills (`load_skill`), política de permisos en cliente (`policy.toml`), pin SHA-256 contra *rug pulls* y compactación de contexto:

```bash
uv run rva chat "Busca en mis notas cómo activar zstd en Btrfs y dime los comandos exactos" --corpus personal
```

---

### Caso 7 · Evals vivas (cada fallo real mejora el sistema)

Cuando una búsqueda en producción no encuentre una nota que sí existía, añádela al dataset vivo:

```bash
uv run rva eval add-failure "cómo configurar compresión zstd en btrfs" \
  --expected "01-Sistemas/Arch-Host/00-Resumen-Host-Arch.md#Btrfs" \
  --kind exact
```

Y ejecuta la suite completa (unitarios + integración real `pgvector` + 8 ataques adversariales + evals de retrieval y organización):

```bash
docker compose up -d postgres
uv run pytest -v
```

---

## 4. Usar modelos locales (Ollama) en lugar de Gemini

En `.env` puedes cambiar el proveedor sin tocar código:

```env
RVA_LLM_PROVIDER=openai_compat
RVA_OPENAI_BASE_URL=http://127.0.0.1:11434/v1
RVA_OPENAI_API_KEY=ollama
RVA_MODEL_FAST=qwen2.5:7b
RVA_MODEL_SYNTHESIS=qwen2.5:14b
```

---

## 5. Estado respecto al plan de Obsidian

- **Completado al 100 % en esta rama de referencia:** Fases 0, 1, 2 (con Docker + PostgreSQL/`pgvector`), 3, 4 núcleo (`harness.py`, `policy.py`, 8 Skills), módulo 4.1 (reranker `bge-reranker-v2-m3`), 4.2 (suite adversarial 8/8), 4.3 (`streamable-http` autenticado), 4.4 (juez LLM calibrado), 4.6 (CI con `pgvector/pgvector:pg17`), 4.7 (adaptador Ollama/OpenAI-compatible) e ingesta/resumen de PDFs (`rva summarize`).
- **Pendiente de uso real / opcionales a la carta (dependen de tus datos reales):**
  - Rellenar tus 20–30 preguntas reales en `evals/retrieval.jsonl` y medir tus vaults reales en `08-Registro-de-Decisiones-y-Resultados.md`.
  - Módulo 4.5 (fine-tuning de embeddings con GPU/Colab cuando tengas volumen de datos).
  - Módulo 4.8 (comparativa con Pydantic AI / LangGraph) y el piloto de 4 semanas en el trabajo con tus incidencias/RFCs reales.
