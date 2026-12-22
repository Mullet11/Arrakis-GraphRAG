import sys
from itertools import cycle
from threading import Event, Thread

from app.document_loader import load_and_split_docs
from app.vector_store import create_vector_store
from app.rag_chain import create_rag_chain


def show_loading(stop):
    for frame in cycle("|/-\\"):
        print(f"\r{frame} Processing question...", end="", flush=True)
        if stop.wait(0.1):
            break


def main():
    print("Loading ")
    chunks = load_and_split_docs("data/dune")
    print(f"  {len(chunks):,} chunk dari 6 novel Dune")

    print("Creating vector store...")
    vector_db = create_vector_store(chunks, index_dir="data/faiss_dune")

    print("Initializing RAG...")
    rag = create_rag_chain(vector_db, return_context=True)

    print("\nRAG is ready! Type 'exit' to quit.\n")

    while True:
        try:
            question = input("❓ Question: ")
        except EOFError:
            break
        if not sys.stdin.isatty():
            print(question)  # tampilkan pertanyaan bila input dari file (demo/screenshot)
        if question.lower() == "exit":
            break

        stop = Event()
        loading = Thread(target=show_loading, args=(stop,), daemon=True)
        loading.start()
        try:
            answer, docs = rag(question)
        finally:
            stop.set()
            loading.join()
            print("\r" + " " * 30 + "\r", end="", flush=True)

        sources = ", ".join(dict.fromkeys(d.metadata.get("source", "?") for d in docs))
        print(f"\n🤖 Answer: {answer}")
        print(f"📚 Sumber chunk: {sources}\n")


if __name__ == "__main__":
    main()
