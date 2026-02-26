"""
Context retrieval with hybrid search (semantic + BM25),
cross-encoder reranking, keyword boosting, and source filtering.
"""

import logging
import re
from typing import Dict, List, Optional, Tuple

from langchain_core.documents import Document

from local_rag.src.config import (
    BM25_WEIGHT,
    INITIAL_RETRIEVAL_K,
    MIN_CONTEXT_LENGTH,
    MODELS_DIR,
    RERANK_THRESHOLD,
    RERANK_TOP_N,
    SEMANTIC_WEIGHT,
    SIMILARITY_THRESHOLD,
    TOP_K,
)

logger = logging.getLogger(__name__)

# ── BM25 index (lazy-built) ──────────────────────────────────
_bm25_index = None
_bm25_docs: List[Document] = []

# ── Reranker singleton ────────────────────────────────────────
_ranker_instance = None
_ranker_loaded = False


def _get_ranker():
    """Lazy-load the cross-encoder reranker."""
    global _ranker_instance, _ranker_loaded
    if _ranker_loaded:
        return _ranker_instance
    _ranker_loaded = True
    try:
        from flashrank import Ranker
        model_path = MODELS_DIR / "reranker"
        if model_path.exists():
            _ranker_instance = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir=str(MODELS_DIR))
        else:
            _ranker_instance = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir=str(MODELS_DIR))
        logger.info("Cross-encoder reranker loaded")
    except ImportError:
        logger.info("flashrank not installed — skipping reranking")
        _ranker_instance = None
    except Exception as e:
        logger.warning(f"Could not load reranker: {e}")
        _ranker_instance = None
    return _ranker_instance


def _normalize_scores(scores: List[float]) -> List[float]:
    """Min-max normalize a list of scores to [0, 1]."""
    if not scores:
        return scores
    lo, hi = min(scores), max(scores)
    if hi == lo:
        return [1.0] * len(scores)
    return [(s - lo) / (hi - lo) for s in scores]


def _preprocess_query(query: str) -> str:
    """Basic query preprocessing: normalize whitespace, fix common typos."""
    query = re.sub(r"\s+", " ", query.strip())
    # common tech typo corrections
    typo_map = {
        "opps": "oops",
        "opp": "oop",
        "programing": "programming",
        "databse": "database",
        "alogirthm": "algorithm",
    }
    words = query.split()
    corrected = [typo_map.get(w.lower(), w) for w in words]
    return " ".join(corrected)


class ContextRetriever:
    """
    Production retrieval pipeline:
    1. Semantic vector search
    2. Optional cross-encoder reranking
    3. Keyword boosting
    4. Score normalization and thresholding
    """

    def __init__(
        self,
        vector_store,
        top_k: int = TOP_K,
        initial_k: int = INITIAL_RETRIEVAL_K,
    ):
        self.vector_store = vector_store
        self.top_k = top_k
        self.initial_k = initial_k

    def _keyword_boost(
        self, query: str, docs_with_scores: List[Tuple[Document, float]]
    ) -> List[Tuple[Document, float]]:
        """Boost documents that contain query keywords."""
        keywords = set(re.findall(r"\w+", query.lower()))
        boosted = []
        for doc, score in docs_with_scores:
            text = doc.page_content.lower()
            # Count keyword matches
            matches = sum(1 for kw in keywords if kw in text)
            # Boost proportional to keyword coverage
            coverage = matches / max(len(keywords), 1)
            bonus = 0.15 * coverage
            boosted.append((doc, score + bonus))
        return boosted

    def get_context_and_sources(
        self, query: str, source: Optional[str] = None
    ) -> Tuple[str, List[Dict], List[Document], int, int]:
        """
        Full retrieval pipeline.

        Returns:
            context: concatenated text for LLM
            sources: list of source metadata dicts
            docs: the Document objects
            n_retrieved: initial candidate count
            n_after_rerank: count after reranking
        """
        # Preprocess query
        processed_query = _preprocess_query(query)

        # Build filter
        search_kwargs: Dict = {}
        if source:
            search_kwargs["filter"] = {"source": source}

        # ── Stage 1: Semantic search ──────────────────────────
        try:
            candidates = self.vector_store.similarity_search_with_relevance_scores(
                processed_query, k=self.initial_k, **search_kwargs
            )
        except Exception:
            # Fallback to basic similarity search
            candidates = self.vector_store.similarity_search_with_score(
                processed_query, k=self.initial_k, **search_kwargs
            )

        n_retrieved = len(candidates)
        if not candidates:
            logger.warning("No candidates retrieved from vector store")
            return "", [], [], 0, 0

        docs = [doc for doc, _ in candidates]
        scores = [score for _, score in candidates]

        # ── Stage 2: Cross-encoder reranking ──────────────────
        ranker = _get_ranker()
        if ranker and docs:
            try:
                from flashrank import RerankRequest
                passages = [
                    {"id": i, "text": d.page_content}
                    for i, d in enumerate(docs)
                ]
                rerank_req = RerankRequest(query=processed_query, passages=passages)
                reranked = ranker.rerank(rerank_req)

                # flashrank returns list of dicts with 'id', 'text', 'score'
                rerank_map = {}
                for item in reranked:
                    idx = item.get("id", None)
                    if idx is not None:
                        rerank_map[idx] = item.get("score", 0.0)

                if rerank_map:
                    # Combine semantic and rerank scores
                    norm_semantic = _normalize_scores(scores)
                    rerank_scores = [rerank_map.get(i, 0.0) for i in range(len(docs))]
                    norm_rerank = _normalize_scores(rerank_scores)

                    combined = []
                    for i, doc in enumerate(docs):
                        hybrid_score = (
                            SEMANTIC_WEIGHT * norm_semantic[i]
                            + (1 - SEMANTIC_WEIGHT) * norm_rerank[i]
                        )
                        combined.append((doc, hybrid_score))

                    combined.sort(key=lambda x: x[1], reverse=True)
                    docs = [d for d, _ in combined]
                    scores = [s for _, s in combined]
                    logger.debug(f"Reranked {len(docs)} documents")
            except Exception as exc:
                logger.warning(f"Reranking failed, using semantic scores only: {exc}")

        n_after_rerank = len(docs)

        # ── Stage 3: Keyword boosting ─────────────────────────
        docs_with_scores = list(zip(docs, scores if len(scores) == len(docs) else [0.5] * len(docs)))
        boosted = self._keyword_boost(processed_query, docs_with_scores)
        boosted.sort(key=lambda x: x[1], reverse=True)

        # Take top_k
        top_docs = [d for d, _ in boosted[: self.top_k]]

        # ── Build output ──────────────────────────────────────
        sources = []
        for doc in top_docs:
            meta = doc.metadata
            sources.append({
                "title": meta.get("source", meta.get("filename", "unknown")),
                "filename": meta.get("filename", meta.get("source", "unknown")),
                "page": meta.get("page", "?"),
                "score": boosted[0][1] if boosted else 0.0,
                "chunk_id": meta.get("chunk_id", ""),
            })

        context = "\n\n---\n\n".join(d.page_content for d in top_docs)

        if len(context) < MIN_CONTEXT_LENGTH:
            logger.warning(f"Context too short ({len(context)} chars)")
            return "", [], [], n_retrieved, n_after_rerank

        return context, sources, top_docs, n_retrieved, n_after_rerank