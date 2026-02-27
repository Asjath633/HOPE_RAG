"""
Central configuration — all settings in one place.
Production-grade with validation and type safety.
"""

import logging
from pathlib import Path
from typing import List, Tuple, Dict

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
LLM_MODEL = "llama3.2"
LLM_TEMPERATURE = 0.1
LLM_MAX_TOKENS = 1024  # Generous for detailed, cited answers
LLM_TIMEOUT = 120       # seconds

# ── Text Processing ────────────────────────────────────────────
CHUNK_SIZE = 800      # slightly smaller for more precise retrieval
CHUNK_OVERLAP = 200
PAGE_OFFSET = 1
MIN_PAGE_CHARS = 20
MIN_DOC_TEXT_CHARS = 500
MIN_CHUNK_CHARS = 40

# ── Retrieval ──────────────────────────────────────────────────
TOP_K = 5
INITIAL_RETRIEVAL_K = 20
RERANK_TOP_N = 7
SIMILARITY_THRESHOLD = 0.22   # Tightened slightly to exclude low-quality noise
RERANK_THRESHOLD = 0.0
MIN_CONTEXT_LENGTH = 50       # Increased to ensure enough context for a good answer
BM25_WEIGHT = 0.3             # weight for BM25 in hybrid search
SEMANTIC_WEIGHT = 0.7         # weight for semantic similarity

# ── Prompt Templates ──────────────────────────────────────────
SYSTEM_PROMPT = """You are a strictly document-grounded AI assistant.

Your mission is to answer using ONLY the information found in the provided <DOCUMENTS>.

GROUNDING RULES:

1. Every factual claim must include a citation in the format [Page N].
2. Use the "PAGE: N" markers in the documents to identify page numbers.
3. Do not output the raw markers like "--- PAGE: N ---".
4. If the documents do not contain relevant information, respond ONLY:
   "The provided documents do not contain information about [X]."
5. NEVER include a citation (e.g., [Page N]) in a refusal or "not found" message.
6. NEVER use information from pages that look like a "Table of Contents", "Index", or "List of Tables" to answer a factual question.
7. You may paraphrase for clarity, but you must not introduce any new information.
8. Each paragraph must contain at least one citation.
9. You must fully explain the concept using complete sentences. Do not respond with only bullet points or headings.

Tone: Professional, precise, evidence-based.
"""

USER_PROMPT_TEMPLATE = """### TASK:
Extract ONLY the statements from the provided documents that directly answer the question.

### STRICT RULES:
- Do NOT explain.
- Do NOT summarize.
- Do NOT include unrelated sections.
- Use bullet points.
- Each bullet point must end with [Page N].
- Do NOT add any text before or after the bullets.

<DOCUMENTS>
{context}
</DOCUMENTS>

### QUESTION:
{question}

### GROUNDED ANSWER:
"""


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