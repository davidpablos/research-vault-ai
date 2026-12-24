# Minimal non-root image for sandboxed execution (Docker or rootless Podman).
# Works both with network (Plane 1: research) and with --network=none (Plane 3: index + MCP).
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Create a non-root user for sandboxed runtime
RUN useradd --create-home --shell /usr/sbin/nologin rva

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY skills ./skills

RUN uv sync --no-dev && chown -R rva:rva /app

USER rva

ENTRYPOINT ["python"]
