"""Nilai keluaran RAG dengan RAGAS (Es dkk., EACL 2024). Juri: Gemini lewat API kompatibel OpenAI.

    $env:EVAL_DIR="eval/v2/final_uas3"; python scripts/ragas_eval.py

Skor di-cache per folder (ragas_cache.json) supaya kuota gratis tidak terbuang saat diulang.
context_relevance_paper memakai prompt asli paper; context_precision dan context_recall butuh jawaban acuan.
"""

import asyncio
import csv
import json
import os
import re
import statistics
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.embeddings import embedding_factory
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecisionWithReference,
    ContextRecall,
    ContextRelevance,
    Faithfulness,
)

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

EVAL_DIR = ROOT / os.getenv("EVAL_DIR", "eval")
CACHE = EVAL_DIR / "ragas_cache.json"
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_EMBED = os.getenv("GEMINI_EMBED", "gemini-embedding-001")
MIN_INTERVAL = float(os.getenv("JUDGE_MIN_INTERVAL", "7"))

client = AsyncOpenAI(
    api_key=os.environ["GOOGLE_API_KEY"],
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    max_retries=6,
)
llm = llm_factory(GEMINI_MODEL, client=client, max_tokens=8192)
emb = embedding_factory("openai", model=GEMINI_EMBED, client=client)

METRICS = {
    "faithfulness": Faithfulness(llm=llm),
    "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=emb, strictness=3),
    "context_relevance": ContextRelevance(llm=llm),
    "context_precision": ContextPrecisionWithReference(llm=llm),
    "context_recall": ContextRecall(llm=llm),
}
NAMES = ["faithfulness", "answer_relevancy", "context_relevance_paper",
         "context_relevance", "context_precision", "context_recall"]
NEEDS_REFERENCE = {"context_precision", "context_recall"}

PAPER_CR_PROMPT = """Please extract relevant sentences from the provided context that can potentially help answer the following question. If no relevant sentences are found, or if you believe the question cannot be answered from the given context, return the phrase "Insufficient Information". While extracting candidate sentences you're not allowed to make any changes to sentences from given context.

Return one extracted sentence per line and nothing else.

question: {question}
context:
{context}"""


def count_sentences(text: str) -> int:
    return len([p for p in re.split(r"(?<=[.!?])\s+|\n+", text) if len(p.strip()) > 3])


async def paper_context_relevance(question: str, contexts: list[str]) -> float:
    context = "\n".join(contexts)
    resp = await client.chat.completions.create(
        model=GEMINI_MODEL,
        temperature=0,
        messages=[{"role": "user", "content": PAPER_CR_PROMPT.format(question=question, context=context)}],
    )
    out = (resp.choices[0].message.content or "").strip()
    if not out or "insufficient information" in out.lower():
        return 0.0
    extracted = [line for line in out.splitlines() if len(line.strip()) > 3]
    return min(1.0, len(extracted) / max(count_sentences(context), 1))


async def score_once(name: str, row: dict) -> float:
    q, a, ctx, ref = row["question"], row["response"], row["retrieved_contexts"], row.get("reference", "")
    if name == "context_relevance_paper":
        return await paper_context_relevance(q, ctx)
    args = {
        "faithfulness": {"user_input": q, "response": a, "retrieved_contexts": ctx},
        "answer_relevancy": {"user_input": q, "response": a},
        "context_relevance": {"user_input": q, "retrieved_contexts": ctx},
        "context_precision": {"user_input": q, "reference": ref, "retrieved_contexts": ctx},
        "context_recall": {"user_input": q, "retrieved_contexts": ctx, "reference": ref},
    }[name]
    result = await METRICS[name].ascore(**args)
    return float(result.value)


async def score(name: str, row: dict):
    for attempt in range(4):
        try:
            return round(await score_once(name, row), 4)
        except Exception as e:  # kuota habis atau JSON rusak dari juri
            wait = 20 * (attempt + 1)
            print(f"  ! {row['id']}::{name}: {type(e).__name__}: {str(e)[:120]} -> ulang {wait}s")
            await asyncio.sleep(wait)
    return "error"


def write_results(rows, cache):
    with (EVAL_DIR / "ragas_scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "type", "question", *NAMES])
        for r in rows:
            writer.writerow([r["id"], r.get("type", ""), r["question"], *[cache.get(f"{r['id']}::{n}") for n in NAMES]])

    print("\n=== Ringkasan RAGAS (rata-rata) ===")
    with (EVAL_DIR / "ragas_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "mean", "n"])
        for n in NAMES:
            vals = [v for r in rows if isinstance(v := cache.get(f"{r['id']}::{n}"), (int, float))]
            mean = statistics.mean(vals) if vals else float("nan")
            writer.writerow([n, round(mean, 4), len(vals)])
            print(f"{n:24s} {mean:.4f}  (n={len(vals)})")


async def main():
    rows = [json.loads(l) for l in (EVAL_DIR / "rag_outputs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    print(f"Juri: {GEMINI_MODEL} | embedding: {GEMINI_EMBED} | {len(rows)} pertanyaan\n")

    for row in rows:
        for name in NAMES:
            key = f"{row['id']}::{name}"
            if key in cache and cache[key] != "error":
                continue
            if name in NEEDS_REFERENCE and not row.get("in_corpus", True):
                cache[key] = None
                continue
            start = time.time()
            cache[key] = await score(name, row)
            print(f"[{row['id']}] {name:24s} = {cache[key]}  ({time.time() - start:.1f}s)")
            CACHE.write_text(json.dumps(cache, indent=1), encoding="utf-8")
            await asyncio.sleep(MIN_INTERVAL)

    write_results(rows, cache)
    print(f"\nTersimpan di {EVAL_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    asyncio.run(main())
