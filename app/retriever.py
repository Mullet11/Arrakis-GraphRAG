"""Retriever v2. Mode: vector (FAISS), hybrid (BM25 + FAISS, RRF), rerank (hybrid + cross-encoder)."""

import re

from rank_bm25 import BM25Okapi

from app import config as C
from app.vector_store import all_chunks, load_vector_store_v2

RRF_K = 60


def tokenize(text: str):
    return re.findall(r"\w+", text.lower())


class VectorSearch:
    def __init__(self, vector_db):
        self.vector_db = vector_db

    def search(self, question: str, k: int = 20):
        return self.vector_db.similarity_search_with_score(question, k=k)


class BM25Search:
    def __init__(self, chunks):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.page_content) for c in chunks])

    def search(self, question: str, k: int = 20):
        scores = self.bm25.get_scores(tokenize(question))
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.chunks[i], float(scores[i])) for i in top]


class HybridSearch:
    """BM25 + FAISS digabung dengan Reciprocal Rank Fusion (Cormack dkk., 2009)."""

    def __init__(self, vector_db, chunks, k_each: int = 20):
        self.vector_db = vector_db
        self.bm25 = BM25Search(chunks)
        self.k_each = k_each

    def search(self, question: str, k: int = 20):
        bm25_docs = [d for d, _ in self.bm25.search(question, k=self.k_each)]
        faiss_docs = self.vector_db.similarity_search(question, k=self.k_each)

        docs, scores = {}, {}
        for ranking in (bm25_docs, faiss_docs):
            for rank, doc in enumerate(ranking, start=1):
                key = (doc.metadata.get("source"), doc.page_content)
                docs[key] = doc
                scores[key] = scores.get(key, 0) + 1 / (RRF_K + rank)

        best = sorted(scores, key=scores.get, reverse=True)[:k]
        return [(docs[key], scores[key]) for key in best]


class HybridRerankSearch:
    """Hybrid untuk recall, lalu cross-encoder untuk presisi. Skornya (0..1) dipakai gate."""

    def __init__(self, vector_db, chunks, model: str, n_candidates: int = 15,
                 device: str = "cpu", max_length: int = 512, k_each: int = 20):
        from sentence_transformers import CrossEncoder

        self.hybrid = HybridSearch(vector_db, chunks, k_each=k_each)
        self.n_candidates = n_candidates
        self.reranker = CrossEncoder(model, device=device, max_length=max_length)
        if device.startswith("cuda"):
            self.reranker.model.half()

    def search(self, question: str, k: int = 3):
        candidates = [d for d, _ in self.hybrid.search(question, k=self.n_candidates)]
        scores = self.reranker.predict([(question, d.page_content) for d in candidates], batch_size=8)
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return [(d, float(s)) for d, s in ranked[:k]]


def build_retriever(mode: str = "rerank"):
    db = load_vector_store_v2(C.INDEX_DIR_V2)
    if mode == "vector":
        return VectorSearch(db)
    if mode == "hybrid":
        return HybridSearch(db, all_chunks(db), k_each=C.K_EACH)
    if mode == "rerank":
        return HybridRerankSearch(
            db, all_chunks(db),
            model=C.RERANK_MODEL_V2,
            n_candidates=C.N_CANDIDATES,
            device=C.RERANK_DEVICE,
            max_length=C.RERANK_MAX_LENGTH,
            k_each=C.K_EACH,
        )
    raise ValueError(f"mode tidak dikenal: {mode} (vector | hybrid | rerank)")
