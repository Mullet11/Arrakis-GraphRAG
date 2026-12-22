"""Server web Arrakis RAG: python server.py lalu buka http://localhost:8000"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import requests
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import config as C
from app.graph_retriever import GraphRetriever
from app.rag_chain_v2 import RAGv2
from app.retriever import build_retriever

print("Memuat indeks, BM25, reranker, dan graf ...")
graph = GraphRetriever()
rag = RAGv2(build_retriever("rerank"), graph=graph if graph.ok else None)

app = FastAPI(title="Arrakis RAG")
app.mount("/static", StaticFiles(directory="web"), name="static")


class ChatIn(BaseModel):
    question: str


@app.on_event("startup")
def warmup():
    try:
        # muat Qwen sebelum browser dibuka dan tahan di memori (default Ollama: dibuang setelah 5 menit)
        ollama = C.OPENAI_BASE_URL.removesuffix("/v1")
        requests.post(f"{ollama}/api/generate", json={"model": C.CHAT_MODEL, "keep_alive": -1}, timeout=300).raise_for_status()
        print("Model siap.")
    except Exception as e:
        print("Pemanasan gagal, cek apakah Ollama jalan:", e)


@app.get("/")
def index():
    return FileResponse("web/index.html")


@app.get("/api/health")
def health():
    return {"model": C.CHAT_MODEL, "graph_nodes": graph.G.number_of_nodes(),
            "gate_threshold": rag.gate_threshold, "top_k": rag.top_k}


@app.post("/api/chat")
def chat(body: ChatIn):
    def sse(kind, data):
        return f"data: {json.dumps({'type': kind, 'data': data}, ensure_ascii=False)}\n\n"

    def events():
        try:
            for kind, data in rag.stream(body.question.strip()):
                if kind == "done":
                    data = {k: v for k, v in data.items() if k != "docs"}
                yield sse(kind, data)
        except Exception as e:
            print("Error /api/chat:", repr(e))
            yield sse("error", f"{type(e).__name__}: {e}")

    return StreamingResponse(events(), media_type="text/event-stream")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
