"""Bangun indeks v2: chunk novel (+ wiki) -> BGE-M3 -> FAISS.

Jalankan saat Ollama tidak memakai GPU (`ollama stop qwen3.5:4b`) supaya BGE-M3 muat di VRAM 4 GB.

    python scripts/build_index_v2.py                # novel + wiki, GPU
    python scripts/build_index_v2.py --novels-only
    python scripts/build_index_v2.py --cpu
"""

import argparse
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from app import config as C
from app.document_loader import load_dune_chunks, load_wiki_chunks
from app.vector_store import build_vector_store_v2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--novels-only", action="store_true")
    args = ap.parse_args()

    chunks = load_dune_chunks(C.DUNE_DIR, C.CHUNK_SIZE_V2, C.CHUNK_OVERLAP_V2)
    if not args.novels_only:
        chunks += load_wiki_chunks(C.WIKI_CHUNKS)
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = i

    print(f"Total {len(chunks):,} chunk")
    counts = Counter((c.metadata.get("book") or c.metadata.get("source_type"), c.metadata.get("kind")) for c in chunks)
    for (source, kind), n in sorted(counts.items(), key=str):
        print(f"  {source} / {kind}: {n}")

    device = "cpu" if args.cpu else "cuda"
    print(f"\nEmbedding BGE-M3 di {device} ...")
    start = time.time()
    build_vector_store_v2(chunks, C.INDEX_DIR_V2, device=device)
    print(f"Selesai: {C.INDEX_DIR_V2} ({time.time() - start:.0f} dtk)")


if __name__ == "__main__":
    main()
