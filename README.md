# Arrakis GraphRAG (UAS Kecerdasan Bisnis)

Chatbot tanya-jawab enam novel Dune: hybrid retrieval (BGE-M3 + BM25, RRF), reranker
bge-reranker-v2-m3, knowledge graph dari Dune Wiki (NetworkX), gate penolakan, dan Qwen3.5-4B lokal via Ollama.

Cara cepat: klik dua kali `start.bat`. Run pertama membuat venv `.venv` di folder ini (torch CUDA + requirements),
lalu cek Ollama, menyalakan server, dan membuka http://localhost:8000 saat model siap.

Perintah lain di PowerShell dari folder `arrakis-graphrag`, venv aktif (`.venv\Scripts\Activate.ps1`).

| Langkah | Perintah |
|---|---|
| Teks novel dari PDF | `python scripts/prepare_dune.py "E:\Semester 5\Kecerdasan Bisnis\UAS\buku"` |
| Ambil Dune Wiki | `python scripts/fetch_wiki.py --max-pages 400` |
| Chunk wiki + graf | `python scripts/process_wiki.py` |
| Indeks FAISS (GPU, Ollama berhenti) | `python scripts/build_index_v2.py` |
| Tanya di terminal | `python scripts/ask.py "Apa itu stillsuit?"` |
| Ablasi retrieval | `python scripts/run_rag_eval_v2.py --mode vector --no-llm` (juga `hybrid`, `rerank`) |
| Eval sistem final | `python scripts/run_rag_eval_v2.py --questions eval/questions_uas.jsonl --graph --out final_uas3` |
| RAGAS (juri Gemini) | `$env:EVAL_DIR="eval/v2/final_uas3"; python scripts/ragas_eval.py` |
| Demo web | `start.bat` |

## Struktur

```
app/config.py            pengaturan dari .env
app/document_loader.py   v1: chunk 500/50 (tutor) | v2: chunk sadar struktur novel + chunk wiki
app/vector_store.py      v1: FAISS + embedding server | v2: FAISS + BGE-M3
app/retriever.py         vector, hybrid (BM25 + FAISS, RRF), rerank (hybrid + cross-encoder)
app/graph_retriever.py   entitas di pertanyaan -> fakta graf [G]
app/guard.py             cek pertanyaan dan jawaban (prompt injection), cek nomor sitasi
app/rag_chain.py         RAG tutor asli (baseline)
app/rag_chain_v2.py      cek pertanyaan -> retrieval + graf -> gate -> prompt bersitasi -> Qwen -> cek jawaban dan sitasi
server.py, web/          UI FastAPI
```

Baseline = RAG tutor (`main.py`, `scripts/run_rag_eval.py`), hasilnya di `eval/baseline_tutor/`.
