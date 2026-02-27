"""
Production Streamlit Web Interface for Local RAG System.
Features: Premium dark UI, streaming responses, document management,
chat history, source citations, and system health monitoring.
"""

import logging
import sys
import time
import base64
from pathlib import Path
from typing import Optional

import streamlit as st

# Path setup
sys.path.append(str(Path(__file__).parent))

from local_rag.src.config import PDF_DIR, get_existing_pdfs, get_pdf_names
from local_rag.src.rag_chain import RAGPipeline, RAGResponse
from local_rag.src.vectorstore import get_document_count

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ── Page Config ───────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Document Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Premium CSS ───────────────────────────────────────────────
st.markdown("""
<style>
/* ── Import Premium Font ────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Root Variables ─────────────────────────────────── */
:root {
    --bg-primary: #0a0a0f;
    --bg-secondary: #12121a;
    --bg-card: #1a1a2e;
    --bg-card-hover: #1f1f35;
    --bg-input: #16162a;
    --accent-primary: #6c63ff;
    --accent-secondary: #a78bfa;
    --accent-gradient: linear-gradient(135deg, #6c63ff, #a78bfa, #c084fc);
    --accent-glow: rgba(108, 99, 255, 0.3);
    --text-primary: #e8e8f0;
    --text-secondary: #9898b0;
    --text-muted: #6b6b80;
    --border-color: rgba(108, 99, 255, 0.15);
    --border-active: rgba(108, 99, 255, 0.4);
    --success: #22c55e;
    --warning: #f59e0b;
    --error: #ef4444;
    --info: #3b82f6;
    --radius: 12px;
    --radius-lg: 16px;
    --radius-sm: 8px;
    --shadow: 0 4px 24px rgba(0, 0, 0, 0.3);
    --shadow-glow: 0 0 30px rgba(108, 99, 255, 0.15);
    --transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
}

/* ── Global ─────────────────────────────────────────── */
html, body, [data-testid="stAppViewContainer"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    background: var(--bg-primary) !important;
    color: var(--text-primary) !important;
}

.stApp {
    background: var(--bg-primary) !important;
}

/* ── Header ─────────────────────────────────────────── */
.main-header {
    background: linear-gradient(135deg, rgba(108, 99, 255, 0.08), rgba(167, 139, 250, 0.05));
    border: 1px solid var(--border-color);
    border-radius: var(--radius-lg);
    padding: 1.5rem 2rem;
    margin-bottom: 1.5rem;
    backdrop-filter: blur(10px);
}
.main-header h1 {
    background: var(--accent-gradient);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 1.8rem;
    font-weight: 700;
    margin: 0 0 0.3rem 0;
    letter-spacing: -0.02em;
}
.main-header p {
    color: var(--text-secondary);
    font-size: 0.9rem;
    margin: 0;
}

/* ── Stats Bar ──────────────────────────────────────── */
.stats-bar {
    display: flex;
    gap: 1rem;
    margin-bottom: 1.5rem;
}
.stat-card {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: var(--radius);
    padding: 0.8rem 1.2rem;
    flex: 1;
    text-align: center;
    transition: var(--transition);
}
.stat-card:hover {
    border-color: var(--border-active);
    box-shadow: var(--shadow-glow);
    transform: translateY(-1px);
}
.stat-value {
    font-size: 1.5rem;
    font-weight: 700;
    background: var(--accent-gradient);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.stat-label {
    font-size: 0.75rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 0.2rem;
}

/* ── Chat Messages ──────────────────────────────────── */
.user-msg {
    background: linear-gradient(135deg, rgba(108, 99, 255, 0.12), rgba(167, 139, 250, 0.08));
    border: 1px solid rgba(108, 99, 255, 0.2);
    border-radius: var(--radius) var(--radius) 4px var(--radius);
    padding: 1rem 1.25rem;
    margin: 0.75rem 0;
    margin-left: 15%;
    animation: slideInRight 0.3s ease-out;
}
.user-msg .msg-label {
    font-size: 0.7rem;
    color: var(--accent-secondary);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 0.4rem;
    font-weight: 600;
}
.user-msg .msg-text {
    color: var(--text-primary);
    font-size: 0.95rem;
    line-height: 1.5;
}

.assistant-msg {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: var(--radius) var(--radius) var(--radius) 4px;
    padding: 1.25rem 1.5rem;
    margin: 0.75rem 0;
    margin-right: 5%;
    animation: slideInLeft 0.3s ease-out;
}
.assistant-msg .msg-label {
    font-size: 0.7rem;
    color: var(--success);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 0.4rem;
    font-weight: 600;
    display: flex;
    align-items: center;
    gap: 0.4rem;
}
.assistant-msg .msg-text {
    color: var(--text-primary);
    font-size: 0.95rem;
    line-height: 1.7;
}

/* ── Sources Panel ──────────────────────────────────── */
.sources-panel {
    background: rgba(34, 197, 94, 0.06);
    border: 1px solid rgba(34, 197, 94, 0.15);
    border-radius: var(--radius-sm);
    padding: 0.75rem 1rem;
    margin-top: 0.75rem;
}
.sources-panel .sources-title {
    font-size: 0.7rem;
    color: var(--success);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-weight: 600;
    margin-bottom: 0.4rem;
}
.source-item {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    background: rgba(34, 197, 94, 0.1);
    border: 1px solid rgba(34, 197, 94, 0.2);
    border-radius: 6px;
    padding: 0.25rem 0.6rem;
    margin: 0.2rem;
    font-size: 0.78rem;
    color: var(--text-secondary);
    transition: var(--transition);
}
.source-item:hover {
    background: rgba(34, 197, 94, 0.18);
    border-color: rgba(34, 197, 94, 0.35);
}

/* ── Metrics ────────────────────────────────────────── */
.metrics-row {
    display: flex;
    gap: 0.75rem;
    margin-top: 0.5rem;
}
.metric-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    background: rgba(108, 99, 255, 0.08);
    border: 1px solid rgba(108, 99, 255, 0.15);
    border-radius: 20px;
    padding: 0.2rem 0.6rem;
    font-size: 0.72rem;
    color: var(--text-muted);
}

/* ── Sidebar ────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: var(--bg-secondary) !important;
    border-right: 1px solid var(--border-color) !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdown"] {
    color: var(--text-primary) !important;
}

.sidebar-header {
    background: var(--accent-gradient);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 1.1rem;
    font-weight: 700;
    margin-bottom: 0.5rem;
}

.pdf-item {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: var(--radius-sm);
    padding: 0.6rem 0.8rem;
    margin: 0.4rem 0;
    display: flex;
    align-items: center;
    justify-content: space-between;
    transition: var(--transition);
}
.pdf-item:hover {
    border-color: var(--border-active);
    background: var(--bg-card-hover);
}
.pdf-name {
    font-size: 0.82rem;
    color: var(--text-primary);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    max-width: 180px;
}

/* ── Status Badges ──────────────────────────────────── */
.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.3rem 0.7rem;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 500;
}
.status-ready {
    background: rgba(34, 197, 94, 0.12);
    color: var(--success);
    border: 1px solid rgba(34, 197, 94, 0.25);
}
.status-pending {
    background: rgba(245, 158, 11, 0.12);
    color: var(--warning);
    border: 1px solid rgba(245, 158, 11, 0.25);
}
.status-error {
    background: rgba(239, 68, 68, 0.12);
    color: var(--error);
    border: 1px solid rgba(239, 68, 68, 0.25);
}

/* ── Buttons ────────────────────────────────────────── */
.stButton > button {
    background: var(--accent-gradient) !important;
    color: white !important;
    border: none !important;
    border-radius: var(--radius-sm) !important;
    padding: 0.5rem 1.2rem !important;
    font-weight: 600 !important;
    font-family: 'Inter', sans-serif !important;
    transition: var(--transition) !important;
    box-shadow: 0 2px 12px rgba(108, 99, 255, 0.25) !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 20px rgba(108, 99, 255, 0.4) !important;
}

/* ── Input ──────────────────────────────────────────── */
.stTextInput > div > div > input,
.stChatInput > div > div > textarea {
    background: var(--bg-input) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: var(--radius) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', sans-serif !important;
    padding: 0.75rem 1rem !important;
    transition: var(--transition) !important;
}
.stTextInput > div > div > input:focus,
.stChatInput > div > div > textarea:focus {
    border-color: var(--accent-primary) !important;
    box-shadow: 0 0 0 3px rgba(108, 99, 255, 0.15) !important;
}

/* ── File Uploader ──────────────────────────────────── */
[data-testid="stFileUploader"] {
    background: var(--bg-card) !important;
    border: 2px dashed var(--border-color) !important;
    border-radius: var(--radius) !important;
    padding: 1rem !important;
    transition: var(--transition) !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: var(--accent-primary) !important;
}

/* ── Expanders ──────────────────────────────────────── */
.streamlit-expanderHeader {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', sans-serif !important;
}

/* ── Dividers ───────────────────────────────────────── */
hr {
    border: none !important;
    border-top: 1px solid var(--border-color) !important;
    margin: 1rem 0 !important;
}

/* ── Scrollbar ──────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg-primary); }
::-webkit-scrollbar-thumb {
    background: var(--border-color);
    border-radius: 3px;
}
::-webkit-scrollbar-thumb:hover { background: var(--accent-primary); }

/* ── Animations ─────────────────────────────────────── */
@keyframes slideInRight {
    from { opacity: 0; transform: translateX(20px); }
    to { opacity: 1; transform: translateX(0); }
}
@keyframes slideInLeft {
    from { opacity: 0; transform: translateX(-20px); }
    to { opacity: 1; transform: translateX(0); }
}
@keyframes fadeIn {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
}
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.5; }
}

.thinking-indicator {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    color: var(--accent-secondary);
    font-size: 0.85rem;
    animation: pulse 1.5s ease-in-out infinite;
    padding: 0.5rem 0;
}

/* ── Welcome Card ───────────────────────────────────── */
.welcome-card {
    background: linear-gradient(135deg, rgba(108, 99, 255, 0.06), rgba(167, 139, 250, 0.04));
    border: 1px solid var(--border-color);
    border-radius: var(--radius-lg);
    padding: 2rem;
    text-align: center;
    margin: 2rem auto;
    max-width: 600px;
    animation: fadeIn 0.5s ease-out;
}
.welcome-card h2 {
    color: var(--text-primary);
    font-size: 1.3rem;
    margin-bottom: 0.5rem;
}
.welcome-card p {
    color: var(--text-secondary);
    font-size: 0.9rem;
    line-height: 1.6;
}
.welcome-features {
    display: flex;
    gap: 1rem;
    margin-top: 1.5rem;
    justify-content: center;
    flex-wrap: wrap;
}
.feature-pill {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 20px;
    padding: 0.4rem 1rem;
    font-size: 0.8rem;
    color: var(--text-secondary);
}

/* ── Toast / Alert ──────────────────────────────────── */
.stAlert {
    border-radius: var(--radius-sm) !important;
    font-family: 'Inter', sans-serif !important;
}

/* ── Select boxes ───────────────────────────────────── */
.stSelectbox > div > div {
    background: var(--bg-input) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: var(--radius-sm) !important;
}

/* Hide Streamlit branding */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Ensure directories ────────────────────────────────────────
PDF_DIR.mkdir(parents=True, exist_ok=True)

# ── Session State ─────────────────────────────────────────────
if "rag" not in st.session_state:
    st.session_state.rag = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "needs_reindex" not in st.session_state:
    st.session_state.needs_reindex = False
if "current_pdf" not in st.session_state:
    st.session_state.current_pdf = None
if "show_preview" not in st.session_state:
    st.session_state.show_preview = False
if "index_count" not in st.session_state:
    st.session_state.index_count = 0


def save_uploaded_file(uploaded_file) -> bool:
    """Save an uploaded file to PDF_DIR."""
    try:
        dest = PDF_DIR / uploaded_file.name
        with open(dest, "wb") as f:
            f.write(uploaded_file.getbuffer())
        return True
    except Exception as exc:
        logger.error(f"Failed to save {uploaded_file.name}: {exc}")
        return False


def clear_cache() -> None:
    """Reset the RAG pipeline for reinitialisation."""
    st.session_state.rag = None
    st.session_state.needs_reindex = True


def render_message(msg: RAGResponse, index: int) -> None:
    """Render a single Q&A message pair with premium styling."""
    # User message
    st.markdown(f"""
    <div class="user-msg">
        <div class="msg-label">You</div>
        <div class="msg-text">{msg.query}</div>
    </div>
    """, unsafe_allow_html=True)

    # Assistant message
    answer_html = msg.answer.replace("\n", "<br>")
    st.markdown(f"""
    <div class="assistant-msg">
        <div class="msg-label">🧠 AI Assistant</div>
        <div class="msg-text">{answer_html}</div>
    </div>
    """, unsafe_allow_html=True)

    # Sources
    if msg.sources:
        sources_html = ""
        seen = set()
        for src in msg.sources:
            filename = src.get("filename", src.get("title", "unknown"))
            page = src.get("page", "?")
            key = f"{filename}:p{page}"
            if key not in seen:
                seen.add(key)
                sources_html += f'<span class="source-item">📄 {filename} · Page {page}</span>'

        st.markdown(f"""
        <div class="sources-panel">
            <div class="sources-title">📎 Sources</div>
            <div>{sources_html}</div>
        </div>
        """, unsafe_allow_html=True)

    # Metrics
    metrics_html = ""
    if msg.latency_ms:
        metrics_html += f'<span class="metric-chip">⏱ {msg.latency_ms:.0f}ms</span>'
    if msg.retrieved:
        metrics_html += f'<span class="metric-chip">🔍 {msg.retrieved} retrieved</span>'
    if msg.reranked:
        metrics_html += f'<span class="metric-chip">📊 {msg.reranked} reranked</span>'

    if metrics_html:
        st.markdown(f'<div class="metrics-row">{metrics_html}</div>', unsafe_allow_html=True)


def render_sidebar() -> None:
    """Render the premium sidebar with document management."""
    with st.sidebar:
        st.markdown('<div class="sidebar-header">🧠 RAG Intelligence</div>', unsafe_allow_html=True)

        # ── Pipeline Status ────────────────────────────
        if st.session_state.rag:
            stats = st.session_state.rag.get_stats()
            st.markdown(
                '<span class="status-badge status-ready">● Pipeline Ready</span>',
                unsafe_allow_html=True,
            )
            st.caption(
                f"📊 {stats['vector_store']['total_documents']} chunks indexed | "
                f"🤖 {stats['llm_model']}"
            )
        else:
            st.markdown(
                '<span class="status-badge status-pending">● Not Initialised</span>',
                unsafe_allow_html=True,
            )

        st.divider()

        # ── File Upload ────────────────────────────────
        st.markdown("##### 📁 Upload Documents")
        uploaded = st.file_uploader(
            "Drop PDF files here",
            type="pdf",
            accept_multiple_files=True,
            help="Upload one or more PDF files to index.",
            label_visibility="collapsed",
        )

        if uploaded:
            existing = {p.name for p in get_existing_pdfs()}
            new_count = 0
            for f in uploaded:
                if f.name not in existing:
                    if save_uploaded_file(f):
                        new_count += 1
            if new_count:
                clear_cache()
                st.success(f"✅ {new_count} new file(s) uploaded")
                st.info("Click **Initialise RAG** below to index.")

        st.divider()

        # ── Available PDFs ─────────────────────────────
        pdfs = get_existing_pdfs()
        st.markdown(f"##### 📄 Documents ({len(pdfs)})")

        if pdfs:
            names = [p.name for p in pdfs]
            choices = ["All Documents"] + names
            choice = st.selectbox(
                "Filter by document",
                choices,
                index=0,
                key="pdf_filter",
                label_visibility="collapsed",
            )
            st.session_state.current_pdf = None if choice == "All Documents" else choice

            # Show PDF list
            for p in pdfs:
                cols = st.columns([0.85, 0.15])
                with cols[0]:
                    st.markdown(
                        f'<div class="pdf-name">📄 {p.name}</div>',
                        unsafe_allow_html=True,
                    )
                with cols[1]:
                    if st.button("🗑", key=f"del_{p.name}", help=f"Delete {p.name}"):
                        try:
                            p.unlink()
                            clear_cache()
                            st.rerun()
                        except Exception as e:
                            st.error(f"Error: {e}")
        else:
            st.caption("No documents uploaded yet.")

        st.divider()

        # ── Pipeline Controls ──────────────────────────
        st.markdown("##### ⚡ Pipeline Controls")

        col1, col2 = st.columns(2)
        with col1:
            init_label = "🔁 Re-init" if st.session_state.rag else "🚀 Initialise"
            if st.button(init_label, use_container_width=True, key="init_rag"):
                with st.spinner("🔄 Loading models & indexing..."):
                    try:
                        st.session_state.rag = RAGPipeline(
                            force_reindex=st.session_state.needs_reindex
                        )
                        # Auto-index if no documents in store
                        doc_count = get_document_count()
                        if doc_count == 0 and get_existing_pdfs():
                            count = st.session_state.rag.index_documents()
                            st.session_state.index_count = count
                        else:
                            st.session_state.index_count = doc_count
                        st.session_state.needs_reindex = False
                        st.rerun()
                    except Exception as e:
                        st.error(f"❌ Init failed: {e}")
                        logger.exception("Pipeline init failed")

        with col2:
            if st.button("🔄 Re-index", use_container_width=True, key="reindex"):
                if st.session_state.rag:
                    with st.spinner("📥 Re-indexing all documents..."):
                        count = st.session_state.rag.index_documents(force=True)
                        st.session_state.index_count = count
                        st.success(f"✅ {count} chunks indexed")
                        time.sleep(1)
                        st.rerun()
                else:
                    st.warning("Initialise pipeline first")

        # Clear chat
        if st.button("🧹 Clear Chat", use_container_width=True, key="clear_chat"):
            st.session_state.messages = []
            st.rerun()

        st.divider()

        # ── System Info ────────────────────────────────
        with st.expander("🔧 System Info", expanded=False):
            if st.session_state.rag:
                stats = st.session_state.rag.get_stats()
                st.markdown(f"""
                - **Embedding**: `{stats['embedding_model'].split('/')[-1]}`
                - **LLM**: `{stats['llm_model']}`
                - **LLM Status**: {stats['llm_status']}
                - **Chunks**: {stats['vector_store']['total_documents']}
                - **Mode**: {'🐢 Low Resource' if stats['low_resource_mode'] else '🚀 Standard'}
                """)
            else:
                st.caption("Pipeline not initialised")


def render_main_content() -> None:
    """Render the main chat area."""

    # ── Header ─────────────────────────────────────────
    st.markdown("""
    <div class="main-header">
        <h1>🧠 Document Intelligence</h1>
        <p>Upload documents, ask questions, get AI-powered answers with source citations</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Stats Bar ──────────────────────────────────────
    pdfs = get_existing_pdfs()
    
    # Calculate live chunk count from vector store
    if st.session_state.rag:
        try:
            if st.session_state.current_pdf:
                # Try filtering by 'filename' or 'source' (for backward compatibility)
                # Note: Chroma '$or' requires a specific syntax, simplest for now is check filename
                # which we just standardized in ingestion.py
                all_data = st.session_state.rag.store._collection.get(
                    where={"filename": st.session_state.current_pdf}
                )
                
                # Fallback if filename metadata is missing (pre-update chunks)
                if not all_data or not all_data['ids']:
                     all_data = st.session_state.rag.store._collection.get(
                        where={"source": st.session_state.current_pdf}
                    )
                
                chunk_count = len(all_data['ids']) if all_data and all_data['ids'] else 0
            else:
                # Global count
                chunk_count = st.session_state.rag.store._collection.count()
                st.session_state.index_count = chunk_count # Keep session state in sync
        except Exception as e:
            logger.error(f"Error fetching chunk count: {e}")
            chunk_count = st.session_state.index_count
    else:
        chunk_count = 0
        
    msg_count = len(st.session_state.messages)

    st.markdown(f"""
    <div class="stats-bar">
        <div class="stat-card">
            <div class="stat-value">{len(pdfs)}</div>
            <div class="stat-label">Documents</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">{chunk_count}</div>
            <div class="stat-label">{'Current' if st.session_state.current_pdf else 'Total'} Chunks</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">{msg_count}</div>
            <div class="stat-label">Conversations</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">{'✓' if st.session_state.rag else '—'}</div>
            <div class="stat-label">Pipeline Status</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Chat Area ──────────────────────────────────────
    if not st.session_state.rag:
        st.markdown("""
        <div class="welcome-card">
            <h2>Welcome to Document Intelligence</h2>
            <p>Upload your PDF documents and ask questions to get precise,
            citation-backed answers powered by local AI.</p>
            <div class="welcome-features">
                <span class="feature-pill">📄 PDF Upload</span>
                <span class="feature-pill">🔍 Smart Retrieval</span>
                <span class="feature-pill">🧠 Local LLM</span>
                <span class="feature-pill">📎 Source Citations</span>
                <span class="feature-pill">⚡ Streaming</span>
            </div>
            <p style="margin-top: 1.5rem; font-size: 0.82rem;">
                👈 Upload a PDF and click <strong>Initialise</strong> in the sidebar to get started.
            </p>
        </div>
        """, unsafe_allow_html=True)
        return

    # ── Chat History ───────────────────────────────────
    chat_container = st.container()
    with chat_container:
        if not st.session_state.messages:
            st.markdown("""
            <div class="welcome-card" style="margin-top: 1rem;">
                <h2>Ready to Answer</h2>
                <p>The pipeline is loaded. Type a question below to query your documents.</p>
                <div class="welcome-features">
                    <span class="feature-pill">Try: "What are the main topics?"</span>
                    <span class="feature-pill">Try: "Summarise page 5"</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            for i, msg in enumerate(st.session_state.messages):
                render_message(msg, i)

    # ── Query Input ────────────────────────────────────
    st.markdown("---")

    query_cols = st.columns([0.85, 0.15])
    with query_cols[0]:
        query = st.text_input(
            "Ask a question about your documents",
            key="query_input",
            placeholder="Type your question here...",
            label_visibility="collapsed",
        )
    with query_cols[1]:
        send = st.button("🚀 Ask", use_container_width=True, key="send_btn")

    if (query and send) or (query and query != st.session_state.get("last_query", "")):
        st.session_state.last_query = query

        # Show thinking indicator
        thinking = st.empty()
        thinking.markdown(
            '<div class="thinking-indicator">🧠 Retrieving context and generating answer…</div>',
            unsafe_allow_html=True,
        )

        try:
            # Use streaming for better UX
            token_iter, sources, context = st.session_state.rag.query_stream(
                query, source=st.session_state.current_pdf
            )

            # Collect streamed tokens
            response_text = st.empty()
            full_response = ""
            for token in token_iter:
                full_response += token
                response_text.markdown(
                    f'<div class="assistant-msg"><div class="msg-label">🧠 AI Assistant</div>'
                    f'<div class="msg-text">{full_response.replace(chr(10), "<br>")}</div></div>',
                    unsafe_allow_html=True,
                )

            thinking.empty()
            response_text.empty()

            # Post-stream hallucination validation
            validated_answer = st.session_state.rag.validate_streamed_answer(
                full_response, context, sources
            )

            # Build RAGResponse for history
            resp = RAGResponse(
                query=query,
                answer=validated_answer,
                sources=sources or [],
                context=context,
            )
            st.session_state.messages.append(resp)
            
            # Sync index count to ensure UI doesn't drift
            if st.session_state.rag:
                st.session_state.index_count = get_document_count()
                
            st.rerun()

        except Exception as e:
            thinking.empty()
            logger.exception("Query failed")
            st.error(f"❌ Error: {e}")

    # ── PDF Preview ────────────────────────────────────
    if st.session_state.current_pdf:
        path = PDF_DIR / st.session_state.current_pdf
        if path.exists():
            with st.expander(f"📄 Preview: {path.name}", expanded=False):
                try:
                    data = path.read_bytes()
                    b64 = base64.b64encode(data).decode()
                    st.components.v1.html(
                        f'<iframe src="data:application/pdf;base64,{b64}" '
                        f'width="100%" height="500" style="border: none; border-radius: 8px;">'
                        f'</iframe>',
                        height=520,
                    )
                    st.download_button(
                        "⬇️ Download PDF",
                        data,
                        file_name=path.name,
                        mime="application/pdf",
                    )
                except Exception as e:
                    st.warning(f"Could not preview: {e}")


def main() -> None:
    """Application entry point."""
    render_sidebar()
    render_main_content()


if __name__ == "__main__":
    main()