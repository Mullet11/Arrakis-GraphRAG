"""Tanya-jawab RAG v2 di terminal.

    python scripts/ask.py                       # interaktif
    python scripts/ask.py "Apa itu stillsuit?"  # satu pertanyaan
    python scripts/ask.py --mode hybrid --no-graph
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from app.graph_retriever import GraphRetriever
from app.rag_chain_v2 import RAGv2
from app.retriever import build_retriever


def ask(rag, question):
    for kind, data in rag.stream(question):
        if kind == "sources":
            print("\n📚 Sumber:" + ("  (DITOLAK GATE)" if data["gated"] else ""))
            for s in data["sources"]:
                print(f"   [{s['n']}] {s['label']}  (skor {s['score']})")
            if data["entities"]:
                print(f"   [G] graf: {', '.join(data['entities'])}")
            print("\n🤖 ", end="", flush=True)
        elif kind == "token":
            print(data, end="", flush=True)
        else:
            ttft = f"{data['ttft']:.1f}s" if data["ttft"] else "-"
            print(f"\n\n⏱  retrieval {data['t_retrieval']:.1f}s | token pertama {ttft} | total {data['t_total']:.1f}s\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--mode", default="rerank", choices=["vector", "hybrid", "rerank"])
    ap.add_argument("--no-graph", action="store_true")
    args = ap.parse_args()

    print("Memuat indeks dan model ...")
    graph = None if args.no_graph else GraphRetriever()
    rag = RAGv2(build_retriever(args.mode), graph=graph if graph and graph.ok else None)
    rag.llm.invoke("Jawab satu kata: siap?")

    if args.question:
        ask(rag, args.question)
        return
    print("Siap. Ketik 'exit' untuk keluar.")
    while (question := input("❓ Pertanyaan: ").strip()).lower() != "exit":
        if question:
            ask(rag, question)


if __name__ == "__main__":
    main()
