"""
Langkah 1 evaluasi: jalankan RAG tutor (Qwen3.5-2B lokal + FAISS) untuk setiap
pertanyaan uji, simpan jawaban + konteks yang diambil, lalu hitung validasi
chunk dari slide tutor: recall@k dan MRR.

Sebuah chunk dianggap relevan bila memuat salah satu frasa bukti ("evidence")
yang ditulis untuk pertanyaan tersebut.

Pakai (server lokal harus sudah jalan):
    python scripts/run_rag_eval.py
Hasil: eval/rag_outputs.jsonl, eval/retrieval_metrics.csv
"""

import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.document_loader import load_and_split_docs
from app.rag_chain import TOP_K, create_rag_chain
from app.retriever import HybridRerankSearch
from app.vector_store import create_vector_store

QUESTIONS = ROOT / "eval" / "questions.jsonl"
OUT_JSONL = ROOT / "eval" / "rag_outputs.jsonl"
OUT_RETR = ROOT / "eval" / "retrieval_metrics.csv"
K_DEEP = 10  # untuk melihat apakah chunk relevan ada di luar top-3


def is_relevant(text: str, evidence: list[str]) -> bool:
    t = text.lower()
    return any(e.lower() in t for e in evidence)


def main():
    import os

    os.chdir(ROOT)
    questions = [json.loads(l) for l in QUESTIONS.read_text(encoding="utf-8").splitlines() if l.strip()]

    print("Loading index...")
    chunks = load_and_split_docs("data/dune")
    vector_db = create_vector_store(chunks, index_dir="data/faiss_dune")
    retriever = HybridRerankSearch(vector_db, chunks, model="cross-encoder/ms-marco-MiniLM-L-6-v2", n_candidates=30)
    rag = create_rag_chain(vector_db, return_context=True, retriever=retriever)

    rows, retr_rows = [], []
    for q in questions:
        print(f"\n[{q['id']}] {q['question']}")
        t0 = time.time()
        answer, docs = rag(q["question"])
        latency = time.time() - t0
        print(f"  -> {answer[:200]}  ({latency:.1f}s)")

        # retrieval metrics (recall@k, MRR) pada top-K_DEEP
        deep = [d for d, _ in retriever.search(q["question"], k=K_DEEP)]
        evidence = q.get("evidence", [])
        ranks = [i + 1 for i, d in enumerate(deep) if is_relevant(d.page_content, evidence)]
        first = ranks[0] if ranks else None
        retr_rows.append({
            "id": q["id"],
            "has_answer_in_corpus": q.get("in_corpus", True),
            f"hit@{TOP_K}": int(bool(first and first <= TOP_K)) if evidence else "",
            f"hit@{K_DEEP}": int(bool(first)) if evidence else "",
            "first_relevant_rank": first or "",
            f"rr@{TOP_K}": (1 / first if first and first <= TOP_K else 0) if evidence else "",
            f"rr@{K_DEEP}": (1 / first if first else 0) if evidence else "",
        })

        rows.append({
            **q,
            "response": answer,
            "retrieved_contexts": [d.page_content for d in docs],
            "retrieved_sources": [d.metadata.get("source", "") for d in docs],
            "latency_s": round(latency, 2),
        })

    OUT_JSONL.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    with OUT_RETR.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(retr_rows[0].keys()))
        w.writeheader()
        w.writerows(retr_rows)

    scored = [r for r in retr_rows if r[f"hit@{TOP_K}"] != ""]
    n = len(scored)
    print("\n=== Validasi chunk (pertanyaan yang jawabannya ada di korpus) ===")
    print(f"recall@{TOP_K} : {sum(r[f'hit@{TOP_K}'] for r in scored) / n:.3f}")
    print(f"recall@{K_DEEP}: {sum(r[f'hit@{K_DEEP}'] for r in scored) / n:.3f}")
    print(f"MRR@{TOP_K}    : {sum(r[f'rr@{TOP_K}'] for r in scored) / n:.3f}")
    print(f"MRR@{K_DEEP}   : {sum(r[f'rr@{K_DEEP}'] for r in scored) / n:.3f}")
    print(f"\nTersimpan: {OUT_JSONL.relative_to(ROOT)}, {OUT_RETR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
