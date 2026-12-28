-- Initialize PostgreSQL extensions required by research-vault-ai.
-- Executed automatically on first container boot via /docker-entrypoint-initdb.d/.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
