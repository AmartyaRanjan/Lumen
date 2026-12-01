"""All settings in one place. Override any of them with an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # langchain_project/
DOCS_DIR = Path(os.getenv("DOCS_DIR", ROOT.parent / "docs"))   # shared with the Draco project
TRANSCRIPTS_DIR = ROOT / "data" / "transcripts"     # hand-made text for files whose formulas are images
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", ROOT / "data" / "chroma"))
COLLECTION = "rl_notes"

CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.1")                       # served by Ollama
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")       # runs locally
SEARXNG_URL = os.getenv("SEARXNG_URL", "http://localhost:8888")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
TOP_K = int(os.getenv("TOP_K", "5"))
