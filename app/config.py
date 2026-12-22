import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")


def env_int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def env_float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


# LLM lokal lewat Ollama (API kompatibel OpenAI)
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:11434/v1")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or "ollama"
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3.5:4b")
LLM_MAX_TOKENS = env_int("LLM_MAX_TOKENS", 450)
LLM_TIMEOUT_S = env_float("LLM_TIMEOUT_S", 45)

# v1 (baseline tutor): embedding lewat server OpenAI-compatible
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-nomic-embed-text-v1.5")

# v2 (UAS): embedding dan reranker dijalankan langsung di Python
EMBED_MODEL_V2 = os.getenv("EMBED_MODEL_V2", "BAAI/bge-m3")
RERANK_MODEL_V2 = os.getenv("RERANK_MODEL_V2", "BAAI/bge-reranker-v2-m3")
EMBED_DEVICE = os.getenv("EMBED_DEVICE", "cpu")
RERANK_DEVICE = os.getenv("RERANK_DEVICE", "cpu")

DUNE_DIR = os.getenv("DUNE_DIR", "data/dune")
WIKI_CHUNKS = os.getenv("WIKI_CHUNKS", "data/processed/wiki.jsonl")
GRAPH_PATH = os.getenv("GRAPH_PATH", "data/graph/dune_kg.graphml")
INDEX_DIR_V2 = os.getenv("INDEX_DIR_V2", "data/faiss_v2")

CHUNK_SIZE_V2 = env_int("CHUNK_SIZE_V2", 1200)
CHUNK_OVERLAP_V2 = env_int("CHUNK_OVERLAP_V2", 200)
K_EACH = env_int("K_EACH", 20)              # kandidat dari BM25 dan dari FAISS
N_CANDIDATES = env_int("N_CANDIDATES", 15)  # kandidat RRF yang dinilai reranker
TOP_K_V2 = env_int("TOP_K_V2", 4)           # chunk yang masuk prompt
RERANK_MAX_LENGTH = env_int("RERANK_MAX_LENGTH", 512)
GATE_THRESHOLD = env_float("GATE_THRESHOLD", 0.05)
