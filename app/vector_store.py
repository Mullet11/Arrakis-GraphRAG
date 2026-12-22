from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_openai import OpenAIEmbeddings

from app import config as C


def get_embeddings():
    """v1 (baseline tutor): embedding dari server lokal OpenAI-compatible."""
    return OpenAIEmbeddings(
        model=C.EMBEDDING_MODEL,
        base_url=C.OPENAI_BASE_URL,
        api_key=C.OPENAI_API_KEY,
        check_embedding_ctx_length=False,
        chunk_size=256,
    )


def create_vector_store(chunks, index_dir: str | None = None):
    embeddings = get_embeddings()
    if index_dir and (Path(index_dir) / "index.faiss").exists():
        return FAISS.load_local(index_dir, embeddings, allow_dangerous_deserialization=True)

    db = FAISS.from_documents(chunks, embeddings)
    if index_dir:
        db.save_local(index_dir)
    return db


def get_bge_m3(device: str | None = None):
    from langchain_huggingface import HuggingFaceEmbeddings

    device = device or C.EMBED_DEVICE
    emb = HuggingFaceEmbeddings(
        model_name=C.EMBED_MODEL_V2,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 16},
    )
    model = emb._client
    model.max_seq_length = 512
    if device.startswith("cuda"):
        model.half()  # fp16 supaya muat di VRAM 4 GB
    return emb


def build_vector_store_v2(chunks, index_dir: str, device: str = "cuda"):
    db = FAISS.from_documents(chunks, get_bge_m3(device), distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT)
    db.save_local(index_dir)
    return db


def load_vector_store_v2(index_dir: str, device: str | None = None):
    if not (Path(index_dir) / "index.faiss").exists():
        raise FileNotFoundError(f"Indeks {index_dir} belum ada. Jalankan: python scripts/build_index_v2.py")
    return FAISS.load_local(index_dir, get_bge_m3(device), allow_dangerous_deserialization=True)


def all_chunks(db):
    docs = db.docstore._dict.values()
    return sorted(docs, key=lambda d: d.metadata.get("chunk_id", 0))
