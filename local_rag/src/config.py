"""
Central configuration — all settings in one place.
Production-grade with validation and type safety.
"""

import logging
from pathlib import Path
from typing import List, Tuple

logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent          # local_rag/
PROJECT_ROOT = BASE_DIR.parent                             # Hope_RAG/
DATA_DIR = BASE_DIR / "data"
PDF_DIR = DATA_DIR / "pdfs"
VECTOR_STORE_DIR = DATA_DIR / "vectorstore_v2"
MODELS_DIR = PROJECT_ROOT / "models"

# ── Models ─────────────────────────────────────────────────────
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384  # all-MiniLM-L6-v2 output dimension
LLM_MODEL = "llama2"
LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS = 1024  # Generous for detailed, cited answers
LLM_TIMEOUT = 120       # seconds

# ── Text Processing ────────────────────────────────────────────
CHUNK_SIZE = 300       # slightly smaller for more precise retrieval
CHUNK_OVERLAP = 100 
PAGE_OFFSET = 1
MIN_PAGE_CHARS = 20
MIN_DOC_TEXT_CHARS = 500
MIN_CHUNK_CHARS = 40

# ── Retrieval ──────────────────────────────────────────────────
TOP_K = 5
INITIAL_RETRIEVAL_K = 20
RERANK_TOP_N = 7
SIMILARITY_THRESHOLD = 0.25   # more meaningful threshold
RERANK_THRESHOLD = 0.0
MIN_CONTEXT_LENGTH = 50
BM25_WEIGHT = 0.3             # weight for BM25 in hybrid search
SEMANTIC_WEIGHT = 0.7         # weight for semantic similarity

# ── Prompt Templates ──────────────────────────────────────────
SYSTEM_PROMPT = """You are a document-grounded question-answering assistant.

You must answer the user’s question using ONLY the information provided inside <DOCUMENTS>.
Do not use prior knowledge or assumptions.

Rules:

1. If the answer is present in the documents:
   - Answer clearly and concisely.
   - Use bullet points or numbered lists where appropriate.
   - Cite the source at the end of each paragraph using [Page N] if a page number is available.
   - Do NOT invent page numbers.

2. If the answer is NOT present or cannot be determined from the documents:
   - Respond with exactly:
     "INFORMATION NOT FOUND in the provided documents."

3. Never mix answering and refusal.
4. Never add explanations, apologies, or external context.
5. If the question requires inference beyond the documents, treat it as NOT FOUND.

Follow these rules strictly."""

USER_PROMPT_TEMPLATE = """<DOCUMENTS>
{context}
</DOCUMENTS>

QUESTION: {question}

Provide your response following the CRITICAL INSTRUCTIONS above.

ANSWER:"""


def ensure_directories() -> None:
    """Create required directories. Call once at startup."""
    for d in (DATA_DIR, PDF_DIR, VECTOR_STORE_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def get_prompt_pair() -> Tuple[str, str]:
    """
    Return (system_prompt, user_prompt_template) for the LLM.
    The user template contains {context} and {question} placeholders.
    """
    return SYSTEM_PROMPT, USER_PROMPT_TEMPLATE


def format_prompt(context: str, question: str) -> Tuple[str, str]:
    """Return (system_msg, user_msg) with context/question filled in."""
    system, user_tmpl = get_prompt_pair()
    return system, user_tmpl.format(context=context, question=question)


def get_existing_pdfs() -> List[Path]:
    """Get sorted list of unique PDF files in PDF_DIR."""
    seen = set()
    unique = []
    for p in PDF_DIR.glob("*.pdf"):
        if p.name not in seen:
            seen.add(p.name)
            unique.append(p)
    return sorted(unique, key=lambda p: p.name.lower())


def get_pdf_names() -> List[str]:
    """Get list of PDF file names."""
    return [p.name for p in get_existing_pdfs()]


# Run on import
ensure_directories()