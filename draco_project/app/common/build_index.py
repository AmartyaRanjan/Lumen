"""Ingest docs/ into the shared knowledge base (SQLite + HNSW + BM25). Both implementations read this same file.
    python -m app.common.build_index [--rebuild]"""
from __future__ import annotations

import argparse
import asyncio

from bond import SQLiteStore, create_embedder, ingest

from app.common.config import Config
from app.common.loaders import load_dir


async def main(rebuild: bool = False) -> None:
    cfg = Config()
    docs = load_dir(cfg.docs_dir)
    for d in docs:
        print(f"{d.source}: {len(d.text):,} chars" + (f" (skipped identical: {', '.join(d.duplicates)})" if d.duplicates else ""))
    emb = create_embedder(cfg.embedder)
    if rebuild and cfg.kb_path.exists():
        cfg.kb_path.unlink()
    cfg.kb_path.parent.mkdir(parents=True, exist_ok=True)
    store = SQLiteStore(str(cfg.kb_path), emb.dim)
    n = await ingest(store, emb, [(d.document_id, d.text) for d in docs], source_names={d.document_id: d.source for d in docs},
                     size=cfg.chunk_size, overlap=cfg.chunk_overlap)
    print(f"ingested {n} chunks from {len(docs)} documents -> {cfg.kb_path}")
    await store.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    asyncio.run(main(ap.parse_args().rebuild))
