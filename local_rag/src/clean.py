"""Cleanup script — reset vector store and clear cached data."""

import shutil
import sys
from pathlib import Path

# Use config paths for consistency
try:
    from local_rag.src.config import DATA_DIR, VECTOR_STORE_DIR
except ImportError:
    # Fallback for standalone execution
    DATA_DIR = Path(__file__).resolve().parent.parent / "data"
    VECTOR_STORE_DIR = DATA_DIR / "vectorstore_v2"


def cleanup() -> None:
    """Remove all vector store data. Run when Streamlit is NOT running."""
    folders_to_clean = [
        VECTOR_STORE_DIR,
        DATA_DIR / "vectorstore",
        DATA_DIR / "vectorstore_prod",
    ]

    cleaned = 0
    for folder in folders_to_clean:
        if folder.exists():
            try:
                shutil.rmtree(folder)
                print(f"  ✅ Deleted: {folder}")
                cleaned += 1
            except PermissionError:
                print(f"  ❌ Cannot delete {folder} — is Streamlit running?")
                print("     Close Streamlit and try again.")
                sys.exit(1)
            except Exception as e:
                print(f"  ⚠️ Error deleting {folder}: {e}")

    if cleaned:
        print(f"\n🎉 Cleanup complete! Removed {cleaned} folder(s).")
    else:
        print("\n✓ Nothing to clean — vector store directories don't exist.")
    print("   You can now run: streamlit run app.py")


if __name__ == "__main__":
    cleanup()