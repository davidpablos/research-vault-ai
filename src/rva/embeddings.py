"""CPU-friendly ONNX embeddings (`fastembed`, zero PyTorch) + Apache-2.0 cross-encoder reranker.

Supports:
- `intfloat/multilingual-e5-small` (384d, MIT) registered via `TextEmbedding.add_custom_model`
  with E5 `"passage: "` and `"query: "` prefixes (configurable for ablation evals).
- `jinaai/jina-embeddings-v2-base-es` (768d, Apache-2.0, native in fastembed).
- `HashEmbeddingProvider`: fast deterministic offline embedder for CI/unit tests.
- `CrossEncoderReranker`: `BAAI/bge-reranker-v2-m3` (Apache-2.0, work-safe) for Module 4.1.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import unicodedata
from typing import Protocol

import numpy as np

E5_SMALL_MODEL = "intfloat/multilingual-e5-small"
E5_SMALL_REVISION = "onnx-v1"
JINA_ES_MODEL = "jinaai/jina-embeddings-v2-base-es"
BGE_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"

_CUSTOM_E5_REGISTERED = False


class EmbeddingProvider(Protocol):
    model_name: str
    model_revision: str
    dim: int

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, query: str) -> np.ndarray: ...


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (mat / norms).astype(np.float32)


def register_e5_small() -> None:
    """Register `intfloat/multilingual-e5-small` as a custom ONNX model in fastembed."""
    global _CUSTOM_E5_REGISTERED
    if _CUSTOM_E5_REGISTERED:
        return
    from fastembed import TextEmbedding
    from fastembed.common.model_description import ModelSource, PoolingType

    with contextlib.suppress(ValueError):
        TextEmbedding.add_custom_model(
            model=E5_SMALL_MODEL,
            pooling=PoolingType.MEAN,
            normalization=True,
            sources=ModelSource(hf=E5_SMALL_MODEL),
            dim=384,
            model_file="onnx/model.onnx",
            description="Multilingual E5 Small (384d, MIT, ONNX)",
            license="MIT",
            size_in_gb=0.47,
        )
    _CUSTOM_E5_REGISTERED = True


class FastEmbedProvider:
    """ONNX CPU embedding provider via `fastembed` (no PyTorch required)."""

    def __init__(
        self,
        model_name: str = E5_SMALL_MODEL,
        *,
        use_prefixes: bool = True,
        cache_dir: str | None = None,
    ) -> None:
        # Silence tqdm/HF progress bars so MCP stdio stdout is never corrupted
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("TQDM_DISABLE", "1")

        self.model_name = model_name
        self.use_prefixes = use_prefixes
        self.cache_dir = cache_dir or os.getenv("FASTEMBED_CACHE_PATH")
        self.model_revision = E5_SMALL_REVISION if model_name == E5_SMALL_MODEL else "fastembed-default"
        self.dim = 768 if "jina" in model_name else 384
        self._model = None

    def _ensure_loaded(self):
        if self._model is not None:
            return self._model
        from fastembed import TextEmbedding

        if self.model_name == E5_SMALL_MODEL:
            register_e5_small()
        self._model = TextEmbedding(
            model_name=self.model_name,
            cache_dir=self.cache_dir,
        )
        return self._model

    def _is_e5(self) -> bool:
        return "e5" in self.model_name.lower()

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        model = self._ensure_loaded()
        prepared = [f"passage: {t}" for t in texts] if (self.use_prefixes and self._is_e5()) else texts
        vecs = np.vstack([np.asarray(v, dtype=np.float32) for v in model.embed(prepared)])
        self.dim = int(vecs.shape[1])
        return _l2_normalize(vecs)

    def embed_query(self, query: str) -> np.ndarray:
        model = self._ensure_loaded()
        prepared = f"query: {query}" if (self.use_prefixes and self._is_e5()) else query
        vec = next(iter(model.embed([prepared])))
        arr = np.asarray(vec, dtype=np.float32).reshape(1, -1)
        self.dim = int(arr.shape[1])
        return _l2_normalize(arr)[0]


class HashEmbeddingProvider:
    """Fast deterministic n-gram hashed unit-vector embedder (zero downloads, ideal for CI/tests)."""

    def __init__(
        self,
        dim: int = 384,
        *,
        model_name: str = "hash-ngram-384",
        model_revision: str = "v1",
        use_prefixes: bool = True,
    ) -> None:
        self.dim = dim
        self.model_name = model_name
        self.model_revision = model_revision
        self.use_prefixes = use_prefixes

    @staticmethod
    def _strip_accents(text: str) -> str:
        norm = unicodedata.normalize("NFKD", text.lower())
        return "".join(ch for ch in norm if not unicodedata.combining(ch))

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        cleaned = self._strip_accents(text)
        tokens = re.findall(r"[a-z0-9_\-.:=/]+", cleaned)
        features: list[str] = list(tokens)
        # Add character 3-grams for partial morphological & Spanish/English overlap
        for tok in tokens:
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    features.append(f"c3:{tok[i : i + 3]}")
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            bucket = val % self.dim
            sign = 1.0 if (val >> 63) == 0 else -1.0
            vec[bucket] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode_one(query)


class CrossEncoderReranker:
    """Two-stage reranker using `BAAI/bge-reranker-v2-m3` (Apache-2.0, work-safe)."""

    def __init__(
        self,
        model_name: str = BGE_RERANKER_MODEL,
        cache_dir: str | None = None,
    ) -> None:
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("TQDM_DISABLE", "1")
        self.model_name = model_name
        self.cache_dir = cache_dir or os.getenv("FASTEMBED_CACHE_PATH")
        self._reranker = None

    def _ensure_loaded(self):
        if self._reranker is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._reranker = TextCrossEncoder(
                model_name=self.model_name,
                cache_dir=self.cache_dir,
            )
        return self._reranker

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        reranker = self._ensure_loaded()
        return [float(s) for s in reranker.rerank(query, documents)]


def build_embedding_provider(
    model_name: str = E5_SMALL_MODEL,
    *,
    use_prefixes: bool = True,
    dim: int = 384,
) -> EmbeddingProvider:
    """Factory supporting both ONNX FastEmbed models and the lightweight hash test embedder."""
    if model_name.startswith("hash"):
        return HashEmbeddingProvider(dim=dim, model_name=model_name, use_prefixes=use_prefixes)
    return FastEmbedProvider(model_name=model_name, use_prefixes=use_prefixes)
