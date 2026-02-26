#!/usr/bin/env python3
"""
Local RAG System — Interactive CLI entry point.
For the web UI, run: streamlit run app.py
"""

import argparse
import logging
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning, module=".*retriever.*")

# Add project root to path to support 'local_rag' package imports
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from local_rag.src.config import LLM_MODEL, PDF_DIR, get_existing_pdfs
from local_rag.src.rag_chain import RAGPipeline, RAGResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def print_response(
    response: RAGResponse,
    show_context: bool = False,
) -> None:
    """Pretty-print a RAG response to the console."""
    print("\n" + "=" * 60)
    print(f"Q: {response.query}")
    print("-" * 60)
    print(f"A: {response.answer}")
    print("-" * 60)

    if response.sources:
        print("📄 Sources:")
        for i, src in enumerate(response.sources, 1):
            filename = src.get("filename", src.get("title", "unknown"))
            page = src.get("page", "?")
            print(f"   {i}. {filename} (Page {page})")

    if response.latency_ms:
        print(f"\n⏱ Response time: {response.latency_ms:.0f}ms")

    if show_context and response.context:
        print("\n" + "-" * 60)
        print("📋 Full Context Passed to LLM:")
        print(response.context[:2000])
        if len(response.context) > 2000:
            print(f"... ({len(response.context)} chars total)")

    print("=" * 60 + "\n")


def interactive_chat(rag: RAGPipeline) -> None:
    """Interactive chat loop."""
    stats = rag.get_stats()
    doc_count = stats["vector_store"]["total_documents"]

    print("\n" + "=" * 60)
    print("🤖 Local RAG System Ready!")
    print("=" * 60)
    print(f"📁 PDF Directory: {PDF_DIR}")
    print(f"📊 Documents indexed: {doc_count}")
    print("\nCommands:")
    print("  /quit, /exit — Exit the program")
    print("  /context     — Toggle context display")
    print("  /stats       — Show system statistics")
    print("  /index       — Re-index all documents")
    print("=" * 60 + "\n")

    show_context = False

    while True:
        try:
            question = input("\nYou: ").strip()

            if not question:
                continue

            # ── Commands ──────────────────────────────────
            if question.lower() in ("/quit", "/exit", "quit", "exit"):
                print("Goodbye! 👋")
                break

            if question == "/context":
                show_context = not show_context
                print(f"Context display: {'ON ✓' if show_context else 'OFF'}")
                continue

            if question == "/stats":
                s = rag.get_stats()
                print("\n📊 System Statistics:")
                print(f"  Documents: {s['vector_store']['total_documents']}")
                print(f"  Embedding: {s['embedding_model']}")
                print(f"  LLM: {s['llm_model']} ({s['llm_status']})")
                continue

            if question == "/index":
                print("📥 Re-indexing documents…")
                count = rag.index_documents(force=True)
                print(f"✓ Indexed {count} chunks")
                continue

            # ── Query ─────────────────────────────────────
            print("\n🤔 Thinking…")
            response = rag.query(question)
            print_response(response, show_context)

        except KeyboardInterrupt:
            print("\nGoodbye! 👋")
            break
        except Exception as e:
            logger.exception("Unexpected error")
            print(f"Error: {e}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Local RAG System (CLI)")
    parser.add_argument(
        "--reindex", action="store_true",
        help="Force re-indexing of all documents",
    )
    parser.add_argument(
        "--low-resource", action="store_true",
        help="Enable low-resource mode (slower, less RAM)",
    )
    parser.add_argument(
        "--query", type=str,
        help="Single query mode (non-interactive)",
    )
    args = parser.parse_args()

    try:
        rag = RAGPipeline(
            low_resource_mode=args.low_resource,
            force_reindex=args.reindex,
        )
    except RuntimeError as e:
        print(f"Error: {e}")
        print(f"\nPlease ensure Ollama is running and the model is pulled:")
        print(f"  ollama pull {LLM_MODEL}")
        sys.exit(1)

    doc_count = rag.get_stats()["vector_store"]["total_documents"]
    if doc_count == 0:
        existing = get_existing_pdfs()
        if existing:
            print(f"📥 Found {len(existing)} PDFs — indexing...")
            count = rag.index_documents()
            print(f"✓ Indexed {count} chunks")
        else:
            print("⚠️ No PDFs found. Add PDFs to data/pdfs/ and re-run.")
    else:
        print(f"✓ Vector store has {doc_count} chunks ready")

    if args.query:
        response = rag.query(args.query)
        print_response(response, show_context=True)
        return

    interactive_chat(rag)


if __name__ == "__main__":
    main()