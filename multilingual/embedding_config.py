"""Embedding settings shared by startup and diagnostics without loading ML libraries."""

from dataclasses import dataclass
import os


DEFAULT_EMBED_MODEL = "intfloat/multilingual-e5-large"
EMBED_MODEL_ENV = "YT_RAG_EMBED_MODEL"


@dataclass(frozen=True)
class EmbeddingConfig:
    model: str
    local_path: str
    revision: str
    force_hash: bool

    @classmethod
    def resolve(cls):
        """Read settings after the application's environment files have loaded."""
        return cls(
            model=os.getenv(EMBED_MODEL_ENV, "").strip() or DEFAULT_EMBED_MODEL,
            local_path=os.getenv("YT_RAG_EMBED_LOCAL_PATH", "").strip(),
            revision=os.getenv("YT_RAG_EMBED_REVISION", "").strip(),
            force_hash=os.getenv("YT_RAG_FORCE_HASH_EMBEDDINGS", "").strip().lower()
            in {"1", "true", "yes", "on"},
        )
