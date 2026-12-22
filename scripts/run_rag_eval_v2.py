"""Evaluasi v2: validasi chunk (recall@k, MRR) dan jawaban + konteks untuk RAGAS.

    python scripts/run_rag_eval_v2.py --questions eval/questions_uas.jsonl --graph --out final_uas3
    python scripts/run_rag_eval_v2.py --mode hybrid --no-llm     # ablasi retrieval saja

Hasil: eval/v2/<out>/rag_outputs.jsonl dan retrieval_metrics.csv
"""

import argparse
import csv
import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from app.graph_retriever import GraphRetriever
from app.rag_chain_v2 import RAGv2
from app.retriever import build_retriever

K_LIST = (3, 5, 10)


def first_relevant_rank(docs, evidence):
    for rank, d in enumerate(docs, start=1):
        if any(e.lower() in d.page_content.lower() for e in evidence):
            return rank
    return None


def retrieval_row(q, docs):
    first = first_relevant_rank(docs, q.get("evidence", []))
    row = {"id": q["id"], "in_corpus": q.get("in_corpus", True), "first_relevant_rank": first or ""}
    for k in K_LIST:
        hit = bool(first and first <= k)
        row[f"hit@{k}"] = int(hit) if q.get("evidence") else ""
        row[f"rr@{k}"] = (1 / first if hit else 0) if q.get("evidence") else ""
    return row


def output_row(q, info):
    return {
        **q,
        "response": info["answer"],
        "retrieved_contexts": ([info["graph"]] if info["graph"] else []) + [d.page_content for d in info["docs"]],
        "graph_entities": info["entities"],
        "retrieved_sources": [d.metadata.get("book") or d.metadata.get("title", "") for d in info["docs"]],
        "rerank_scores": [round(s, 4) for s in info["scores"]],
        "gated": info["gated"],
        "latency_s": round(info["t_total"], 2),
        "ttft_s": round(info["ttft"], 2) if info["ttft"] else None,
    }


def print_summary(retr_rows, rows):
    scored = [r for r in retr_rows if r["hit@3"] != ""]
    print(f"\n=== Validasi chunk ({len(scored)} soal dengan bukti di korpus) ===")
    for k in K_LIST:
        recall = sum(r[f"hit@{k}"] for r in scored) / len(scored)
        mrr = sum(r[f"rr@{k}"] for r in scored) / len(scored)
        print(f"recall@{k:<2}: {recall:.3f}   MRR@{k:<2}: {mrr:.3f}")
    if not rows:
        return
    lat = sorted(r["latency_s"] for r in rows)
    p95 = lat[min(len(lat) - 1, round(0.95 * (len(lat) - 1)))]
    print(f"\nLatensi: p50 {statistics.median(lat):.1f}s | p95 {p95:.1f}s | maks {lat[-1]:.1f}s")
    traps = [r for r in rows if not r.get("in_corpus", True)]
    if traps:
        print(f"Soal di luar korpus ditolak gate: {sum(r['gated'] for r in traps)}/{len(traps)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="rerank", choices=["vector", "hybrid", "rerank"])
    ap.add_argument("--questions", default="eval/questions.jsonl")
    ap.add_argument("--out", help="folder hasil di eval/v2/ (default: nama mode)")
    ap.add_argument("--graph", action="store_true", help="tambahkan konteks graf pengetahuan")
    ap.add_argument("--no-llm", action="store_true", help="hanya metrik retrieval")
    args = ap.parse_args()

    out_dir = Path("eval/v2") / (args.out or args.mode + ("_graph" if args.graph else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = [json.loads(l) for l in Path(args.questions).read_text(encoding="utf-8").splitlines() if l.strip()]

    retriever = build_retriever(args.mode)
    rag = None if args.no_llm else RAGv2(retriever, graph=GraphRetriever() if args.graph else None)

    retr_rows, rows = [], []
    for q in questions:
        print(f"\n[{q['id']}] {q['question']}")
        docs = [d for d, _ in retriever.search(q["question"], k=max(K_LIST))]
        retr_rows.append(retrieval_row(q, docs))
        if rag:
            info = rag.answer(q["question"])
            print(f"  -> {info['answer'][:200]}  ({info['t_total']:.1f}s, gated={info['gated']})")
            rows.append(output_row(q, info))

    with (out_dir / "retrieval_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(retr_rows[0]))
        writer.writeheader()
        writer.writerows(retr_rows)
    if rows:
        lines = [json.dumps(r, ensure_ascii=False) for r in rows]
        (out_dir / "rag_outputs.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print_summary(retr_rows, rows)
    print(f"\nTersimpan di {out_dir}")


if __name__ == "__main__":
    main()
