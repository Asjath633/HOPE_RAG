"""
Production-grade hybrid retrieval pipeline:
- Semantic vector search
- BM25 lexical search
- Query expansion
- Cross-encoder reranking
- Heading-aware boosting
- No premature filtering (recall-first design)
"""

import logging
import re
from typing import Dict, List, Optional, Tuple

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from local_rag.src.config import (
    INITIAL_RETRIEVAL_K,
    MODELS_DIR,
    TOP_K,
    SEMANTIC_WEIGHT,
)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# BM25 GLOBALS
# ─────────────────────────────────────────────────────────────
_bm25_index = None
_bm25_docs: List[Document] = []


def build_bm25_index(all_docs: List[Document]):
    """Build BM25 index once at startup."""
    global _bm25_index, _bm25_docs
    _bm25_docs = all_docs
    tokenized = [doc.page_content.lower().split() for doc in all_docs]
    _bm25_index = BM25Okapi(tokenized)
    logger.info("BM25 index built successfully")


# ─────────────────────────────────────────────────────────────
# RERANKER
# ─────────────────────────────────────────────────────────────
_ranker_instance = None


def _get_ranker():
    global _ranker_instance
    if _ranker_instance:
        return _ranker_instance
    try:
        from flashrank import Ranker
        _ranker_instance = Ranker(
            model_name="ms-marco-MiniLM-L-12-v2",
            cache_dir=str(MODELS_DIR),
        )
        logger.info("Cross-encoder reranker loaded")
    except Exception as e:
        logger.warning(f"Could not load reranker: {e}")
        _ranker_instance = None
    return _ranker_instance


# ─────────────────────────────────────────────────────────────
# UTILITIES
# ─────────────────────────────────────────────────────────────
def _normalize(scores: List[float]) -> List[float]:
    if not scores:
        return scores
    lo, hi = min(scores), max(scores)
    if hi == lo:
        return [1.0] * len(scores)
    return [(s - lo) / (hi - lo) for s in scores]


def _expand_query(query: str) -> str:
    """Simple query expansion for better recall."""
    q = query.lower()
    expansion = ""

    if "application" in q:
        expansion += " use cases industry healthcare finance marketing spam fraud recommendation"

    if "ai vs" in q or "difference" in q:
        expansion += " comparison hierarchy relationship"

    return query + expansion


def _heading_boost(doc: Document, score: float) -> float:
    text = doc.page_content.lower()

    # Boost section titles & application sections
    if re.search(r"\bapplication|engellam|saapaadu\b", text):
        score += 0.25

    if re.search(r"\bai vs|machine learning vs|deep learning\b", text):
        score += 0.20

    return score


# ─────────────────────────────────────────────────────────────
# MAIN RETRIEVER
# ─────────────────────────────────────────────────────────────
class ContextRetriever:
    def __init__(self, vector_store, top_k: int = TOP_K, initial_k: int = INITIAL_RETRIEVAL_K):
        self.vector_store = vector_store
        self.top_k = top_k
        self.initial_k = initial_k

    def get_context_and_sources(
        self,
        query: str,
        source: Optional[str] = None,
    ) -> Tuple[str, List[Dict], List[Document], int, int]:

        expanded_query = _expand_query(query)

        # ─────────────────────────
        # Stage 1: Semantic Search
        # ─────────────────────────
        semantic_results = self.vector_store.similarity_search_with_relevance_scores(
            expanded_query,
            k=self.initial_k,
        )

        semantic_docs = [doc for doc, _ in semantic_results]
        semantic_scores = [score for _, score in semantic_results]

        # ─────────────────────────
        # Stage 2: BM25 Search
        # ─────────────────────────
        bm25_docs = []
        bm25_scores = []

        if _bm25_index:
            tokenized_query = expanded_query.lower().split()
            scores = _bm25_index.get_scores(tokenized_query)
            top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:self.initial_k]

            for idx in top_indices:
                bm25_docs.append(_bm25_docs[idx])
                bm25_scores.append(scores[idx])

        # ─────────────────────────
        # Merge Semantic + BM25
        # ─────────────────────────
        combined_dict = {}

        for doc, score in zip(semantic_docs, semantic_scores):
            combined_dict[doc.page_content] = {"doc": doc, "semantic": score, "bm25": 0}

        for doc, score in zip(bm25_docs, bm25_scores):
            if doc.page_content in combined_dict:
                combined_dict[doc.page_content]["bm25"] = score
            else:
                combined_dict[doc.page_content] = {"doc": doc, "semantic": 0, "bm25": score}

        docs = []
        hybrid_scores = []

        semantic_vals = [v["semantic"] for v in combined_dict.values()]
        bm25_vals = [v["bm25"] for v in combined_dict.values()]

        norm_semantic = _normalize(semantic_vals)
        norm_bm25 = _normalize(bm25_vals)

        for i, key in enumerate(combined_dict.keys()):
            doc = combined_dict[key]["doc"]
            hybrid = SEMANTIC_WEIGHT * norm_semantic[i] + (1 - SEMANTIC_WEIGHT) * norm_bm25[i]
            
            # Penalize TOC chunks so actual content rises to the top
            if doc.metadata.get("is_toc", False):
                hybrid -= 0.4
                
            hybrid = _heading_boost(doc, hybrid)

            docs.append(doc)
            hybrid_scores.append(hybrid)

        # Sort by hybrid score
        ranked = sorted(zip(docs, hybrid_scores), key=lambda x: x[1], reverse=True)

        docs = [d for d, _ in ranked]
        scores = [s for _, s in ranked]

        # ─────────────────────────
        # Stage 3: Cross-Encoder Rerank
        # ─────────────────────────
        ranker = _get_ranker()
        if ranker:
            try:
                from flashrank import RerankRequest
                passages = [{"id": i, "text": d.page_content} for i, d in enumerate(docs)]
                rerank_req = RerankRequest(query=expanded_query, passages=passages)
                reranked = ranker.rerank(rerank_req)

                rerank_map = {item["id"]: item["score"] for item in reranked}

                rerank_scores = [rerank_map.get(i, 0.0) for i in range(len(docs))]
                norm_rerank = _normalize(rerank_scores)

                final_scores = [
                    0.5 * scores[i] + 0.5 * norm_rerank[i]
                    for i in range(len(scores))
                ]

                ranked = sorted(zip(docs, final_scores), key=lambda x: x[1], reverse=True)
                docs = [d for d, _ in ranked]
                scores = [s for _, s in ranked]

            except Exception as e:
                logger.warning(f"Reranking failed: {e}")

        # ─────────────────────────
        # Final Top-K (NO threshold filtering)
        # ─────────────────────────
        # Decide how many chunks to send dynamically
        final_k = self.top_k

        if len(scores) > 1:
            score_gap = scores[0] - scores[1]

            # If top result is clearly dominant, return at least 5
            if score_gap > 0.25:
                final_k = max(5, self.top_k)  # never less than 5
            else:
                final_k = min(len(docs), max(5, self.top_k))  # allow top 5+ if available

        top_docs = docs[:final_k]
        top_scores = scores[:final_k]

        # ── Debug Printing for Terminal ───────────────────────
        print(f"\n🚀 Final Ranked Chunks (Top {len(top_docs)}):")
        print(f"{'Rank':<5} | {'Score':<8} | {'Source (Page)':<25} | {'Content Preview'}")
        print("-" * 110)
        for i, (doc, score) in enumerate(zip(top_docs, top_scores)):
            source_info = f"{doc.metadata.get('filename', 'unk')} (P{doc.metadata.get('page', '?')})"
            preview = doc.page_content[:80].replace('\n', ' ')
            print(f"{i+1:<5} | {score:<8.4f} | {source_info:<25} | {preview}...")
        print("-" * 110 + "\n")

        context = "\n\n---\n\n".join(d.page_content for d in top_docs)

        print("\n======= CONTEXT SENT TO LLM =======")
        print(context)
        print("===================================")

        sources = []
        for doc in top_docs:
            meta = doc.metadata
            sources.append({
                "filename": meta.get("filename", "unknown"),
                "page": meta.get("page", "?"),
                "chunk_id": meta.get("chunk_id", ""),
            })

        return context, sources, top_docs, len(semantic_docs), len(top_docs)