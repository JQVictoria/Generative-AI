import os
import json
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv


def _load_env() -> None:
    load_dotenv()
    if not os.environ.get("OPENROUTER_API_KEY"):
        for parent in Path(__file__).resolve().parents:
            env_file = parent / ".env"
            if env_file.is_file():
                load_dotenv(env_file)
                break


_load_env()
openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
if not openrouter_api_key:
    raise RuntimeError("OPENROUTER_API_KEY belum disetel di file .env atau environment.")

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
)

SCRIPT_DIR = Path(__file__).resolve().parent
RETRIEVAL_FILE = SCRIPT_DIR / "15.4 The Retrieval Pipeline.py"
RETRIEVAL_SPEC = importlib.util.spec_from_file_location("rag_retrieval_pipeline", RETRIEVAL_FILE)
if RETRIEVAL_SPEC is None or RETRIEVAL_SPEC.loader is None:
    raise RuntimeError("Tidak dapat memuat file 15.4 The Retrieval Pipeline.py")

RETRIEVAL_MODULE = importlib.util.module_from_spec(RETRIEVAL_SPEC)
sys.modules[RETRIEVAL_SPEC.name] = RETRIEVAL_MODULE
RETRIEVAL_SPEC.loader.exec_module(RETRIEVAL_MODULE)
RetrievedChunk = RETRIEVAL_MODULE.RetrievedChunk
RAGRetriever = RETRIEVAL_MODULE.RAGRetriever


def llm_rerank(
    query: str,
    chunks: list[RetrievedChunk],
    top_k: int = 3,
) -> list[RetrievedChunk]:
    """
    Use an LLM to score each candidate chunk's relevance to the query.
    More accurate than embedding similarity but ~5-10x more expensive.
    Use for top-k=20 -> rerank -> return top-3.
    """
    if not chunks:
        return []

    candidate_texts = "\n\n".join(
        f"[Candidate {i+1}]\n{chunk.text}"
        for i, chunk in enumerate(chunks)
    )

    prompt = f"""Score each candidate's relevance to the query on a scale of 0-10.
Return ONLY a JSON object with a "scores" array of numbers, one per candidate, in order.

Query: {query}

Candidates:
{candidate_texts}

Return format: {{"scores": [score1, score2, ...]}}"""

    response = client.chat.completions.create(
        model=os.environ.get("OPENROUTER_CHAT_MODEL", "openai/gpt-4o-mini"),
        max_tokens=256,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": "Return only valid JSON."},
            {"role": "user", "content": prompt},
        ],
    )

    try:
        raw = json.loads(response.choices[0].message.content or "{}")
        if isinstance(raw, list):
            scores_raw = raw
        elif isinstance(raw, dict):
            if "scores" in raw and isinstance(raw["scores"], list):
                scores_raw = raw["scores"]
            else:
                first_val = next(iter(raw.values()), [])
                scores_raw = first_val if isinstance(first_val, list) else list(raw.values())
        else:
            scores_raw = []
        scores = [float(s) for s in scores_raw]
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return chunks[:top_k]

    scored = [
        (chunk, llm_score)
        for chunk, llm_score in zip(chunks, scores)
    ]
    scored.sort(key=lambda x: x[1], reverse=True)

    reranked = []
    for chunk, llm_score in scored[:top_k]:
        chunk.score = llm_score / 10.0
        reranked.append(chunk)
    return reranked


# Retrieval pipeline with reranking
def retrieve_and_rerank(
    query: str,
    retriever: RAGRetriever,
    first_pass_k: int = 10,
    final_k: int = 3,
) -> list[RetrievedChunk]:
    """Two-stage retrieval: fetch more than needed, then rerank."""
    candidates = retriever.retrieve(query, k=first_pass_k)
    if len(candidates) <= final_k:
        return candidates
    return llm_rerank(query, candidates, top_k=final_k)


if __name__ == "__main__":
    candidates = [
        RetrievedChunk(
            text="Cara memasak nasi goreng kampung dengan bumbu bawang dan kecap.",
            doc_id="resep",
            chunk_index=0,
            score=0.4,
            metadata={},
        ),
        RetrievedChunk(
            text="Reranking pada RAG menilai ulang relevansi kandidat dokumen terhadap query.",
            doc_id="rag_docs",
            chunk_index=0,
            score=0.5,
            metadata={},
        ),
        RetrievedChunk(
            text="LLM reranker memberi skor relevansi tiap chunk sebelum masuk ke prompt akhir.",
            doc_id="rag_docs",
            chunk_index=1,
            score=0.45,
            metadata={},
        ),
    ]

    query = "Bagaimana cara kerja reranking di RAG?"
    top_chunks = llm_rerank(query=query, chunks=candidates, top_k=2)

    print("Hasil Rerank:")
    for rank, item in enumerate(top_chunks, start=1):
        print(f"{rank}. [score={item.score:.2f}] {item.text}")