"""
Complete RAG pipeline — orchestrates ingestion, retrieval, and generation
with streaming support, validation, and comprehensive statistics.
"""

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Set, Tuple

from local_rag.src.config import (
    EMBEDDING_MODEL,
    LLM_MODEL,
    MIN_CONTEXT_LENGTH,
    VECTOR_STORE_DIR,
    format_prompt,
    get_prompt_pair,
)
from local_rag.src.embedding import LocalEmbedder
from local_rag.src.ingestion import DocumentIngester
from local_rag.src.llm import LocalLLM, LowResourceLLM
from local_rag.src.retrieve import ContextRetriever, build_bm25_index
from local_rag.src.vectorstore import (
    add_documents_batch,
    get_document_count,
    get_store_stats,
    get_vector_store,
    reset_vector_store,
)

logger = logging.getLogger(__name__)


@dataclass
class RAGResponse:
    """Structured response from the RAG pipeline."""
    query: str
    answer: str
    sources: List[Dict] = field(default_factory=list)
    raw_sources: Optional[List[Dict]] = None
    context: Optional[str] = None
    context_used: Optional[str] = None  # backward compat
    retrieved: Optional[int] = None
    reranked: Optional[int] = None
    latency_ms: Optional[float] = None


class RAGPipeline:
    """
    Production RAG pipeline.

    Lifecycle:
        1. __init__  → load models, connect to vector store
        2. index_documents() → ingest PDFs and populate vector store
        3. query() / query_stream() → retrieve + generate

    Features:
        - Streaming token generation
        - Response validation (anti-hallucination)
        - Performance metrics
        - Source tracking
    """

    def __init__(
        self,
        low_resource_mode: bool = False,
        force_reindex: bool = False,
    ):
        logger.info("Initialising RAG pipeline...")
        start = time.time()

        self.low_resource_mode = low_resource_mode
        self.embedder = LocalEmbedder()
        self.ingester = DocumentIngester()
        self.llm = LowResourceLLM() if low_resource_mode else LocalLLM()

        if force_reindex:
            reset_vector_store()

        self.store = get_vector_store(force_new=force_reindex)
        self.retriever = ContextRetriever(self.store)

        # Initialize BM25 index with existing documents
        try:
            from chromadb import Collection
            # LangChain Chroma doesn't have a direct 'get all documents' method that returns LangChain Documents easily
            # We fetch them from the collection
            all_data = self.store._collection.get()
            if all_data and all_data['documents']:
                from langchain_core.documents import Document
                docs_to_index = [
                    Document(page_content=text, metadata=meta)
                    for text, meta in zip(all_data['documents'], all_data['metadatas'])
                ]
                build_bm25_index(docs_to_index)
        except Exception as e:
            logger.warning(f"Could not initialize BM25 index: {e}")

        elapsed = time.time() - start
        doc_count = get_document_count()
        logger.info(
            f"RAG pipeline ready in {elapsed:.1f}s — "
            f"{doc_count} chunks in vector store"
        )

    def index_documents(self, force: bool = False) -> int:
        """
        Ingest all PDFs and add to vector store.
        Returns the number of chunks indexed.
        """
        start = time.time()

        if force:
            reset_vector_store()
            self.store = get_vector_store(force_new=True)
            self.retriever = ContextRetriever(self.store)

        docs = self.ingester.ingest()
        if not docs:
            logger.warning("No documents to index")
            return 0

        count = add_documents_batch(docs)
        
        # Refresh BM25 index after new documents are added
        all_data = self.store._collection.get()
        if all_data and all_data['documents']:
            from langchain_core.documents import Document
            docs_to_index = [
                Document(page_content=text, metadata=meta)
                for text, meta in zip(all_data['documents'], all_data['metadatas'])
            ]
            build_bm25_index(docs_to_index)

        elapsed = time.time() - start
        logger.info(f"Indexed {count} chunks in {elapsed:.1f}s")
        return count

    def index_single_pdf(self, pdf_path) -> int:
        """Index a single PDF file. Returns chunk count."""
        from pathlib import Path
        path = Path(pdf_path)
        docs = self.ingester.ingest_single(path)
        if not docs:
            return 0
        return add_documents_batch(docs)

    def query(self, query: str, source: Optional[str] = None) -> RAGResponse:
        """
        Execute a RAG query: retrieve context → generate answer.
        """
        start = time.time()

        # Retrieve context
        ctx, sources, docs, n_ret, n_rerank = self.retriever.get_context_and_sources(
            query, source
        )

        logger.info(f"Retrieved {n_ret} candidates, {n_rerank} after rerank")

        if not ctx:
            return RAGResponse(
                query=query,
                answer="I'm sorry, but I couldn't find relevant information in the provided documents to answer that accurately.",
                latency_ms=(time.time() - start) * 1000,
            )

        # Generate answer
        system_msg, user_msg = format_prompt(ctx, query)
        answer = self.llm.generate(system_msg, user_msg)

        resp = RAGResponse(
            query=query,
            answer=answer,
            sources=sources,
            raw_sources=[d.metadata for d in docs],
            context=ctx,
            context_used=ctx,
            retrieved=n_ret,
            reranked=n_rerank,
            latency_ms=(time.time() - start) * 1000,
        )

        # Validate response
        is_valid = self._validate_response(resp)
        
        # Check for refusal phrases
        not_found_phrases = ["not contain information", "no information", "couldn't find relevant"]
        is_refusal = any(p in resp.answer.lower() for p in not_found_phrases)
        
        if is_refusal:
            # Strip sources if we couldn't find the answer
            resp.sources = []
            # Strip hallucinated citations from refusal message
            resp.answer = re.sub(r"\[Page\s+\d+\]", "", resp.answer).strip()
        elif not is_valid:
            resp.answer = (
                "I'm sorry, but the answer generated doesn't seem to be fully supported "
                "by the provided documents. Please try rephrasing your question."
            )
            resp.sources = []

        return resp

    def query_stream(
        self, query: str, source: Optional[str] = None
    ) -> Tuple[Iterator[str], Optional[List[Dict]], Optional[str]]:
        """
        Streaming RAG query. Returns (token_iterator, sources, context).
        Sources and context are available immediately;
        iterate the token_iterator for the answer.
        """
        ctx, sources, docs, n_ret, n_rerank = self.retriever.get_context_and_sources(
            query, source
        )

        if not ctx:
            def empty_stream():
                yield "I'm sorry, but I couldn't find relevant information in the provided documents to answer that accurately."
            return empty_stream(), [], None

        system_msg, user_msg = format_prompt(ctx, query)
        token_iter = self.llm.generate_chat_stream(system_msg, user_msg)
        return token_iter, sources, ctx

    def validate_streamed_answer(
        self, answer: str, context: Optional[str], sources: Optional[List[Dict]]
    ) -> str:
        """
        Post-validate a streamed answer for hallucination.
        Returns the original answer if valid, or a rejection message.
        """
        resp = RAGResponse(
            query="",
            answer=answer,
            sources=sources or [],
            context=context,
        )
        if not self._validate_response(resp):
            return (
                "I'm sorry, but the answer generated doesn't seem to be fully supported "
                "by the provided documents. Please try rephrasing your question."
            )
        return answer

    def _extract_cited_pages(self, text: str) -> Set[int]:
        """Extract all [Page N] citations from the answer."""
        return set(int(m) for m in re.findall(r"\[Page\s+(\d+)\]", text))

    def _get_context_pages(self, context: str) -> Set[int]:
        """Extract actual page numbers from SOURCE_PAGE_NUMBER headers in context."""
        return set(
            int(m) for m in re.findall(r"SOURCE_PAGE_NUMBER:\s*(\d+)", context)
        )

    def _validate_response(self, resp: RAGResponse) -> bool:
        """
        Multi-layer hallucination detection:
        1. Check for explicit "not found" responses (pass through)
        2. Detect fabricated sequential page citations
        3. Verify cited pages exist in the actual retrieved context
        4. Check word overlap ratio between answer and context
        """
        if not resp.answer or len(resp.answer.strip()) < 20:
            return False

        answer_lower = resp.answer.lower().strip()

        # ── Layer 0: Pass through "not found" answers ─────────
        not_found_phrases = [
            "information not found",
            "i don't know",
            "insufficient information",
            "not present in the document",
            "not found in the provided",
            "does not contain",
            "no information",
            "cannot find",
        ]
        if any(phrase in answer_lower for phrase in not_found_phrases):
            return True

        # ── Layer 1: Detect fabricated sequential citations ───
        cited_pages = self._extract_cited_pages(resp.answer)
        if len(cited_pages) >= 4:
            # Check for suspiciously perfect sequential pattern (1,2,3,4,5...)
            sorted_pages = sorted(cited_pages)
            is_sequential = all(
                sorted_pages[i] + 1 == sorted_pages[i + 1]
                for i in range(len(sorted_pages) - 1)
            )
            if is_sequential and sorted_pages[0] == 1:
                logger.warning(
                    f"HALLUCINATION DETECTED: Perfect sequential citations "
                    f"[Page 1] through [Page {sorted_pages[-1]}] — "
                    f"likely fabricated"
                )
                return False

        # ── Layer 2: Verify cited pages exist in context ──────
        if resp.context is not None and cited_pages:
            context_pages = self._get_context_pages(resp.context)
            if context_pages:
                invalid_pages = cited_pages - context_pages
                validity_ratio = 1.0 - (len(invalid_pages) / len(cited_pages))
                if validity_ratio < 0.5:
                    logger.warning(
                        f"HALLUCINATION DETECTED: {len(invalid_pages)}/{len(cited_pages)} "
                        f"cited pages don't exist in context. "
                        f"Cited: {sorted(cited_pages)}, "
                        f"Available: {sorted(context_pages)}"
                    )
                    return False

        # ── Layer 3: Word overlap ratio ───────────────────────
        if resp.context:
            # Extract meaningful words (4+ chars to skip articles/prepositions)
            ctx_words = set(
                w for w in re.findall(r"\b[a-z]{4,}\b", resp.context.lower())
            )
            ans_words = set(
                w for w in re.findall(r"\b[a-z]{4,}\b", answer_lower)
            )

            if ans_words:
                overlap = ctx_words.intersection(ans_words)
                overlap_ratio = len(overlap) / len(ans_words)

                if overlap_ratio < 0.10:  # Loosened from 0.15 for better compatibility
                    logger.warning(
                        f"HALLUCINATION DETECTED: Only {overlap_ratio:.0%} word overlap "
                        f"between answer and context ({len(overlap)}/{len(ans_words)} words)"
                    )
                    return False

        return True

    def get_stats(self) -> Dict:
        """Get comprehensive pipeline statistics."""
        store_stats = get_store_stats()
        llm_health = self.llm.health_check()

        return {
            "vector_store": store_stats,
            "embedding_model": EMBEDDING_MODEL,
            "llm_model": LLM_MODEL,
            "llm_status": llm_health["status"],
            "low_resource_mode": self.low_resource_mode,
        }