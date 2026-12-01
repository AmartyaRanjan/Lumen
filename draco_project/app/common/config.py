"""One config for both implementations, so the framework is the only variable. Override with env vars."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # draco_project/
REPO = ROOT.parent  # AgenticRAG/ (documents are shared by both projects)


@dataclass(frozen=True)
class Config:
    llm: str = field(default_factory=lambda: os.getenv("LLM_SPEC", "ollama:llama3.1"))
    embedder: str = field(default_factory=lambda: os.getenv("EMBED_SPEC", "local:BAAI/bge-small-en-v1.5"))
    docs_dir: Path = field(default_factory=lambda: Path(os.getenv("DOCS_DIR", REPO / "docs")))
    kb_path: Path = field(default_factory=lambda: Path(os.getenv("KB_PATH", ROOT / "app" / "data" / "kb.db")))
    searxng_url: str = field(default_factory=lambda: os.getenv("SEARXNG_URL", "http://localhost:8888"))
    retrieval_mode: str = field(default_factory=lambda: os.getenv("RETRIEVAL_MODE", "hybrid"))
    k: int = int(os.getenv("TOP_K", "5"))
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "900"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))
    max_iterations: int = int(os.getenv("MAX_ITERATIONS", "3"))  # reformulation rounds
    max_llm_calls: int = int(os.getenv("MAX_LLM_CALLS", "20"))  # execution limit per question
    deadline_s: float = float(os.getenv("DEADLINE_S", "180"))  # wall-clock limit per question
