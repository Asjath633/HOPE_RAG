"""
Document ingestion — PDF loading with OCR fallback, smart chunking,
deduplication, and rich metadata enrichment.
"""

import hashlib
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Set

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

try:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
except ImportError:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

from local_rag.src.config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    MIN_CHUNK_CHARS,
    MIN_DOC_TEXT_CHARS,
    MIN_PAGE_CHARS,
    PAGE_OFFSET,
    PDF_DIR,
)

logger = logging.getLogger(__name__)


def _content_hash(text: str) -> str:
    """Generate a deterministic hash for chunk deduplication."""
    normalized = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def _clean_text(text: str) -> str:
    """Clean extracted text: fix encoding artifacts, normalize whitespace."""
    # Fix common PDF extraction artifacts
    text = text.replace("\x00", "")
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)  # join soft line breaks
    text = re.sub(r"\n{3,}", "\n\n", text)         # collapse excessive newlines
    text = re.sub(r" {2,}", " ", text)              # collapse multiple spaces
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text)   # fix hyphenated line breaks
    return text.strip()


class DocumentIngester:
    """
    Production-grade PDF ingestion pipeline.
    Features: text cleaning, smart chunking, deduplication, metadata enrichment.
    """

    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
    ):
        self.chunker = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", ", ", " ", ""],
            length_function=len,
        )
        self._seen_hashes: Set[str] = set()

    @property
    def PDF_DIR(self) -> Path:
        return PDF_DIR

    def ingest(self, directory: Optional[Path] = None) -> List[Document]:
        """
        Load all PDFs from directory. Returns deduplicated Document list.
        """
        directory = PDF_DIR if directory is None else directory
        documents: List[Document] = []
        self._seen_hashes.clear()

        pdfs = sorted(directory.glob("*.pdf"))
        logger.info(f"Found {len(pdfs)} PDF(s) to ingest")

        for pdf in pdfs:
            try:
                docs = self.load_pdf(pdf)
                documents.extend(docs)
                logger.info(f"  ✓ {pdf.name}: {len(docs)} chunks")
            except Exception as exc:
                logger.error(f"  ✗ {pdf.name}: {exc}")

        logger.info(f"Total: {len(documents)} unique chunks from {len(pdfs)} PDFs")
        return documents

    def load_pdf(self, path: Path) -> List[Document]:
        """Load a single PDF with text extraction and fallback."""
        loader = PyPDFLoader(str(path))
        try:
            raw_docs = loader.load()
        except Exception as exc:
            logger.error(f"PyPDF failed for {path.name}: {exc}")
            return []

        text_len = sum(len(d.page_content) for d in raw_docs)
        if text_len < MIN_DOC_TEXT_CHARS:
            logger.warning(
                f"{path.name}: only {text_len} chars extracted "
                f"(min={MIN_DOC_TEXT_CHARS}). May be a scanned PDF."
            )
            # Try OCR fallback if available
            return self._try_ocr_fallback(path, raw_docs)

        return self._process_pages(raw_docs, path)

    def _try_ocr_fallback(self, path: Path, fallback_docs: List[Document]) -> List[Document]:
        """Attempt OCR extraction; fall back to whatever was extracted."""
        try:
            from langchain_community.document_loaders import UnstructuredPDFLoader
            logger.info(f"Attempting OCR for {path.name}...")
            loader = UnstructuredPDFLoader(str(path), mode="elements")
            ocr_docs = loader.load()
            if sum(len(d.page_content) for d in ocr_docs) > sum(
                len(d.page_content) for d in fallback_docs
            ):
                return self._process_pages(ocr_docs, path)
        except ImportError:
            logger.warning("OCR not available (install unstructured[pdf] for OCR support)")
        except Exception as exc:
            logger.warning(f"OCR failed for {path.name}: {exc}")

        # Use whatever we got from PyPDF
        return self._process_pages(fallback_docs, path)

    def _process_pages(self, docs: List[Document], path: Path) -> List[Document]:
        """Clean, chunk, enrich metadata, and deduplicate."""
        cleaned_pages = []
        for i, doc in enumerate(docs):
            page_num = doc.metadata.get("page", i) + PAGE_OFFSET
            text = _clean_text(doc.page_content)

            if len(text) < MIN_PAGE_CHARS:
                continue

            metadata = {
                "source": path.name,
                "filename": path.name,
                "page": page_num,
                "total_pages": len(docs),
            }
            cleaned_pages.append(Document(page_content=text, metadata=metadata))

        # Chunk the cleaned pages
        chunks = self.chunker.split_documents(cleaned_pages)

        # Filter tiny chunks, deduplicate, and enrich
        result = []
        for chunk in chunks:
            if len(chunk.page_content) < MIN_CHUNK_CHARS:
                continue

            # Detect if this is likely a Table of Contents (TOC) chunk
            dot_count = chunk.page_content.count('.')
            is_toc = dot_count > 15 or any(kw in chunk.page_content.lower()[:50] for kw in ["table of contents", "index", "contents"])
            
            # Generate a unique ID including filename and page to prevent cross-doc overlap
            page = chunk.metadata.get("page", "?")
            content_hash = _content_hash(chunk.page_content)
            chunk_id = f"{path.name}_p{page}_{content_hash}"
            
            if chunk_id in self._seen_hashes:
                continue
            self._seen_hashes.add(chunk_id)

            # Enrich metadata
            chunk.metadata["chunk_id"] = chunk_id
            chunk.metadata["char_count"] = len(chunk.page_content)
            chunk.metadata["is_toc"] = is_toc

            # Add context header for better retrieval
            page = chunk.metadata.get("page", "?")
            source = chunk.metadata.get("source", "unknown")
            chunk.page_content = (
                f"--- DOCUMENT SOURCE: {source} | PAGE: {page} ---\n"
                f"{chunk.page_content}"
            )

            result.append(chunk)

        return result

    def ingest_single(self, path: Path) -> List[Document]:
        """Ingest a single PDF file. Returns chunks."""
        self._seen_hashes.clear()
        return self.load_pdf(path)
