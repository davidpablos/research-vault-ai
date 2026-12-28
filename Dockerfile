# Minimal non-root image for sandboxed execution (Docker or rootless Podman).
# Supports both online plane (research) and offline plane (index + MCP over internal pgvector network).
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH="/cache/fastembed" \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Create a non-root user and cache directory for ONNX models
RUN useradd --create-home --shell /usr/sbin/nologin rva \
    && mkdir -p /cache/fastembed /data/write /data/read \
    && chown -R rva:rva /cache /data

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY skills ./skills
COPY catalog ./catalog

RUN uv sync --no-dev && chown -R rva:rva /app

USER rva

ENTRYPOINT ["rva"]
CMD ["--help"]
