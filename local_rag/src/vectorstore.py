"""
Vector store management — Chroma with singleton pattern,
persistence, and document management operations.
"""

import logging
import shutil
from pathlib import Path
from typing import Dict, List, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document

from local_rag.src.config import VECTOR_STORE_DIR
from local_rag.src.embedding import _get_shared_embeddings

logger = logging.getLogger(__name__)

DEFAULT_COLLECTION_NAME = "rag_production"

_vector_store: Optional[Chroma] = None


def get_vector_store(force_new: bool = False) -> Chroma:
    """
    Return a Chroma vector-store singleton.

    Args:
        force_new: Discard cached instance and create fresh (for reindex).
    """
    global _vector_store

    if _vector_store is not None and not force_new:
        return _vector_store

    persist_dir = Path(VECTOR_STORE_DIR)
    persist_dir.mkdir(parents=True, exist_ok=True)

    embeddings = _get_shared_embeddings()

    _vector_store = Chroma(
        collection_name=DEFAULT_COLLECTION_NAME,
        persist_directory=str(persist_dir),
        embedding_function=embeddings,
    )

    doc_count = _vector_store._collection.count()
    logger.info(
        f"Vector store ready — collection='{DEFAULT_COLLECTION_NAME}', "
        f"documents={doc_count}, persist_dir={persist_dir}"
    )
    return _vector_store


def reset_vector_store() -> None:
    """Clear the cached vector store and delete persisted data."""
    global _vector_store
    persist_dir = Path(VECTOR_STORE_DIR)

    _vector_store = None

    if persist_dir.exists():
        try:
            shutil.rmtree(persist_dir)
            logger.info(f"Deleted vector store at {persist_dir}")
        except PermissionError:
            logger.warning(f"Could not delete {persist_dir} — files may be locked")
        except Exception as exc:
            logger.error(f"Error clearing vector store: {exc}")

    persist_dir.mkdir(parents=True, exist_ok=True)


def get_document_count() -> int:
    """Get the number of documents in the vector store."""
    store = get_vector_store()
    return store._collection.count()


def add_documents_batch(
    documents: List[Document],
    batch_size: int = 500,
) -> int:
    """
    Add documents to the vector store in batches with unique IDs to prevent duplicates.
    Returns the total number of documents added.
    """
    store = get_vector_store()
    total_added = 0

    for i in range(0, len(documents), batch_size):
        batch = documents[i : i + batch_size]
        
        # Extract unique IDs from metadata to prevent climbing counts
        # This ensures Chroma overwrites or ignores existing identical chunks
        ids = [doc.metadata.get("chunk_id") for doc in batch]
        # Filter out None IDs if any (though DocumentIngester should provide them)
        if any(id is None for id in ids):
            ids = None # Fallback to auto-gen if IDs are missing
            
        try:
            store.add_documents(batch, ids=ids)
            total_added += len(batch)
            if len(documents) > batch_size:
                logger.info(
                    f"  Indexed batch {i // batch_size + 1}: "
                    f"{total_added}/{len(documents)} chunks"
                )
        except Exception as exc:
            logger.error(f"Failed to add batch starting at {i}: {exc}")

    logger.info(f"Added {total_added} chunks to vector store")
    return total_added


def get_store_stats() -> Dict:
    """Get vector store statistics."""
    store = get_vector_store()
    count = store._collection.count()
    return {
        "total_documents": count,
        "collection_name": DEFAULT_COLLECTION_NAME,
        "persist_directory": str(VECTOR_STORE_DIR),
    }
