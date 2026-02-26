"""
Local embedding generation using sentence-transformers.
Production-grade with GPU auto-detection, batching, and caching.
"""

import logging
from typing import List, Optional, Union

import torch
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings

from local_rag.src.config import EMBEDDING_MODEL, MODELS_DIR

logger = logging.getLogger(__name__)

# ── Module-level singleton ──────────────────────────────────────
_embeddings_instance: Optional[HuggingFaceEmbeddings] = None

# Batch size for embedding large document sets
EMBEDDING_BATCH_SIZE = 64


def _detect_device() -> str:
    """Auto-detect the best available compute device."""
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        logger.info(f"GPU detected: {device_name}")
        return "cuda"
    logger.info("No GPU detected — using CPU for embeddings")
    return "cpu"


def _get_shared_embeddings() -> HuggingFaceEmbeddings:
    """Return a shared HuggingFaceEmbeddings instance (lazy singleton)."""
    global _embeddings_instance
    if _embeddings_instance is None:
        device = _detect_device()
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL} on {device}")
        _embeddings_instance = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": device},
            encode_kwargs={
                "normalize_embeddings": True,
                "batch_size": EMBEDDING_BATCH_SIZE,
            },
            cache_folder=str(MODELS_DIR),
        )
        # Dimension verification
        dim = len(_embeddings_instance.embed_query("test"))
        logger.info(f"Embedding model loaded — dimension: {dim}, device: {device}")
    return _embeddings_instance


class LocalEmbedder:
    """
    Production wrapper for sentence-transformers embeddings.
    Features: singleton model, GPU auto-detection, batch processing.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        self.embeddings = _get_shared_embeddings()

    def embed_documents(self, texts: Union[List[str], List[Document]]) -> List[List[float]]:
        """Embed a list of texts or Document objects with batching."""
        if not texts:
            return []

        if isinstance(texts[0], Document):
            text_list = [doc.page_content for doc in texts]
        else:
            text_list = list(texts)

        # Log progress for large batches
        n = len(text_list)
        if n > 100:
            logger.info(f"Embedding {n} documents in batches of {EMBEDDING_BATCH_SIZE}...")

        return self.embeddings.embed_documents(text_list)

    def embed_query(self, query: str) -> List[float]:
        """Embed a single query string."""
        return self.embeddings.embed_query(query)

    def get_embedding_model(self) -> HuggingFaceEmbeddings:
        """Return the underlying LangChain embeddings for vector store integration."""
        return self.embeddings


# Backward compatibility alias
EmbeddingManager = LocalEmbedder