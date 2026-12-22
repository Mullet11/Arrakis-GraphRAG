"""RAG v2 (UAS): retrieval + graf -> gate -> prompt bersitasi -> Qwen3.5-4B (Ollama).

Gate terinspirasi CRAG (Yan dkk., 2024): bila skor reranker terbaik di bawah ambang dan graf
tidak menemukan relasi yang ditanyakan, sistem langsung menolak tanpa memanggil LLM.
"""

import re
import time

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from app import config as C

REFUSAL = {
    "id": "Maaf, informasi itu tidak ada di sumber yang saya miliki.",
    "en": "I don't know. The information is not in my sources.",
}

SYSTEM_PROMPT = """Kamu adalah asisten pengetahuan "Arrakis" untuk enam novel Dune karya Frank Herbert.
Aturan wajib:
1. Jawab HANYA berdasarkan KONTEKS bernomor yang diberikan. Jangan memakai pengetahuan dari luar konteks (termasuk film, game, atau buku lain).
2. Setiap kalimat yang berisi fakta diberi sitasi nomor konteks, misalnya [1] atau [2][3]. Fakta dari graf pengetahuan disitasi [G].
3. Jika konteks tidak memuat jawabannya, jawab persis dengan kalimat penolakan: "{refusal}"
4. Jawab dalam bahasa yang sama dengan pertanyaan ({lang_name}). Istilah Dune (misalnya stillsuit, melange, sietch) boleh tetap dalam bahasa aslinya.
5. Jawab ringkas dan langsung: maksimal 6 kalimat."""

ID_WORDS = {
    "apa", "apakah", "siapa", "bagaimana", "mengapa", "kenapa", "kapan", "dimana", "di", "yang",
    "dan", "dari", "itu", "ini", "adalah", "jelaskan", "sebutkan", "dengan", "untuk", "dalam",
    "tentang", "berapa", "mana", "terjadi", "pada", "ke", "oleh", "tidak",
}
TIMEOUT_NOTE = " … (jawaban dipotong karena batas waktu)"


def detect_lang(text: str) -> str:
    words = re.findall(r"[a-zA-Z]+", text.lower())
    hits = sum(w in ID_WORDS for w in words)
    return "id" if hits >= 1 and hits / max(len(words), 1) >= 0.12 else "en"


def source_label(doc) -> str:
    m = doc.metadata
    if m.get("url"):
        return f"{m.get('title', '')} ({m.get('source_type', 'web')})"
    detail = f"Glosarium: {m['term']}" if m.get("term") else m.get("section")
    return " > ".join(filter(None, [m.get("book") or m.get("source", "?"), detail]))


def without_think(pieces):
    """Buang blok <think>...</think> bila Qwen tetap 'berpikir'."""
    thinking = False
    for piece in pieces:
        if "<think>" in piece:
            thinking = True
        if thinking:
            if "</think>" not in piece:
                continue
            thinking = False
            piece = piece.split("</think>", 1)[1]
        if piece:
            yield piece


class RAGv2:
    def __init__(self, retriever, graph=None):
        self.retriever = retriever
        self.graph = graph
        self.top_k = C.TOP_K_V2
        self.gate_threshold = C.GATE_THRESHOLD
        self.use_gate = hasattr(retriever, "reranker")  # gate hanya bermakna untuk skor reranker
        self.llm = ChatOpenAI(
            model=C.CHAT_MODEL,
            base_url=C.OPENAI_BASE_URL,
            api_key=C.OPENAI_API_KEY,
            temperature=0,
            max_tokens=C.LLM_MAX_TOKENS,
            timeout=C.LLM_TIMEOUT_S + 15,
            extra_body={"reasoning_effort": "none"},  # matikan mode thinking supaya cepat
        )

    def messages(self, question: str, docs, lang: str, graph_block: str):
        system = SYSTEM_PROMPT.format(
            refusal=REFUSAL[lang], lang_name="bahasa Indonesia" if lang == "id" else "English"
        )
        context = "\n\n".join(f"[{i}] {d.page_content}" for i, d in enumerate(docs, start=1))
        if graph_block:
            context = f"[G] {graph_block}\n\n{context}"
        return [SystemMessage(system), HumanMessage(f"KONTEKS:\n{context}\n\nPERTANYAAN:\n{question}")]

    def stream(self, question: str):
        """Event berurutan: ("sources", info), ("token", teks)..., ("done", info)."""
        start = time.time()
        lang = detect_lang(question)
        results = self.retriever.search(question, k=self.top_k)
        docs = [d for d, _ in results]
        scores = [float(s) for _, s in results]
        entities, graph_block, graph_answered = (
            self.graph.context_block(question) if self.graph else ([], "", False)
        )
        t_retrieval = time.time() - start
        low_score = not scores or scores[0] < self.gate_threshold
        gated = self.use_gate and low_score and not graph_answered

        sources = [
            {"n": i, "label": source_label(d), "score": round(s, 3), "url": d.metadata.get("url"),
             "preview": d.page_content.split("\n", 1)[-1][:300]}
            for i, (d, s) in enumerate(zip(docs, scores), start=1)
        ]
        yield "sources", {"sources": sources, "gated": gated, "entities": entities, "graph": graph_block}

        ttft, truncated, parts = None, False, []
        t_llm = time.time()
        if gated:
            parts.append(REFUSAL[lang])
            yield "token", REFUSAL[lang]
        else:
            tokens = (chunk.content for chunk in self.llm.stream(self.messages(question, docs, lang, graph_block)))
            for piece in without_think(t for t in tokens if t):
                ttft = ttft or time.time() - start
                parts.append(piece)
                yield "token", piece
                if time.time() - start > C.LLM_TIMEOUT_S:
                    truncated = True
                    parts.append(TIMEOUT_NOTE)
                    yield "token", TIMEOUT_NOTE
                    break

        yield "done", {
            "answer": "".join(parts).strip(), "docs": docs, "scores": scores, "gated": gated, "lang": lang,
            "graph": "" if gated else graph_block, "entities": entities,
            "t_retrieval": t_retrieval, "ttft": ttft, "t_llm": 0.0 if gated else time.time() - t_llm,
            "t_total": time.time() - start, "truncated": truncated,
        }

    def answer(self, question: str) -> dict:
        for kind, payload in self.stream(question):
            if kind == "done":
                return payload
