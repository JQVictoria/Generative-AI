import importlib.util
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI
import numpy as np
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

# Konsisten dengan pola OpenRouter di Phase 2 dan Phase 3.
openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
)

DEFAULT_CHAT_MODEL = "openai/gpt-4o-mini"
DEFAULT_EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b:free"


def _load_module15_symbol(filename: str, module_name: str, symbol: str):
    module15_dir = Path(__file__).resolve().parent.parent / "Module 15 - RAG Fundamentals"
    path = module15_dir / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Tidak dapat memuat {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return getattr(module, symbol)


Chunk = _load_module15_symbol("15.3 Embedding and Indexing Pipeline.py", "rag_15_3", "Chunk")
RAGIndexer = _load_module15_symbol("15.3 Embedding and Indexing Pipeline.py", "rag_15_3", "RAGIndexer")
RAGRetriever = _load_module15_symbol("15.4 The Retrieval Pipeline.py", "rag_15_4", "RAGRetriever")


def embed_texts(
    texts: list[str],
    model: str | None = None,
) -> list[list[float]]:
    """Embed texts with the same OpenRouter client used by Module 16."""
    response = openrouter_client.embeddings.create(
        model=model or os.environ.get("OPENROUTER_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        input=texts,
    )
    return [
        item.embedding
        for item in sorted(response.data, key=lambda result: result.index)
    ]


def generate_hypothetical_document(
    query: str,
    model: str | None = None,
) -> str:
    """
    Ask the LLM via OpenRouter to write a short passage that WOULD answer this query.
    This passage is then used for retrieval instead of the query itself.
    """
    response = openrouter_client.chat.completions.create(
        model=model or os.environ.get("OPENROUTER_CHAT_MODEL", DEFAULT_CHAT_MODEL),
        max_tokens=300,
        messages=[
            {
                "role": "system",
                "content": """Write a short, factual passage (3-5 sentences) that would directly answer
the given question. Write as if you are the ideal document that should be retrieved.
Be specific and informative. Do not say 'this passage' - just write the content.""",
            },
            {"role": "user", "content": f"Question: {query}"},
        ],
    )
    return response.choices[0].message.content


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict


def hyde_retrieve(
    query: str,
    retriever: "RAGRetriever",
    k: int = 5,
    use_both: bool = True,
) -> list["RetrievedChunk"]:
    """
    HyDE retrieval:
    1. Generate a hypothetical answer document
    2. Embed the hypothesis
    3. Retrieve using the hypothesis embedding
    If use_both=True, also retrieve with the original query and merge results.
    """
    count = retriever._collection.count()
    if count == 0:
        return []
    n_results = min(k, count)

    # Generate hypothesis
    hypothesis = generate_hypothetical_document(query)
    print(f"Hypothesis: {hypothesis[:100]}...")

    # Embed hypothesis for retrieval
    h_embedding = embed_texts([hypothesis])[0]
    q_embedding = embed_texts([query])[0]

    # Retrieve with hypothesis embedding
    h_results = retriever._collection.query(
        query_embeddings=[h_embedding],
        n_results=n_results,
        include=["documents", "distances", "metadatas"],
    )

    chunks: list[RetrievedChunk] = []
    seen_ids: set[str] = set()

    for text, dist, meta in zip(
        h_results["documents"][0],
        h_results["distances"][0],
        h_results["metadatas"][0],
    ):
        chunk_id = f"{meta.get('doc_id')}__{text[:30]}"
        if chunk_id not in seen_ids:
            seen_ids.add(chunk_id)
            chunks.append(RetrievedChunk(
                text=text,
                doc_id=meta.get("doc_id", ""),
                chunk_index=meta.get("chunk_index", 0),
                score=round(1 - dist / 2, 4),
                metadata=meta,
            ))

    if use_both:
        # Also retrieve with original query and add unique results
        q_results = retriever._collection.query(
            query_embeddings=[q_embedding],
            n_results=n_results,
            include=["documents", "distances", "metadatas"],
        )
        for text, dist, meta in zip(
            q_results["documents"][0],
            q_results["distances"][0],
            q_results["metadatas"][0],
        ):
            chunk_id = f"{meta.get('doc_id')}__{text[:30]}"
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                chunks.append(RetrievedChunk(
                    text=text,
                    doc_id=meta.get("doc_id", ""),
                    chunk_index=meta.get("chunk_index", 0),
                    score=round(1 - dist / 2, 4),
                    metadata=meta,
                ))

    return sorted(chunks, key=lambda c: c.score, reverse=True)[:k]


if __name__ == "__main__":
    demo_dir = Path(__file__).resolve().parent / ".local_data" / "hyde_demo"
    shutil.rmtree(demo_dir, ignore_errors=True)
    demo_dir.mkdir(parents=True, exist_ok=True)
    try:
        sample_chunks = [
            Chunk(
                text="HyDE generates a hypothetical answer document first, then embeds that answer to improve semantic retrieval.",
                doc_id="hyde_notes",
                chunk_index=0,
                char_start=0,
                char_end=108,
            ),
            Chunk(
                text="BM25 relies on exact keyword overlap and term frequency-inverse document frequency weighting.",
                doc_id="bm25_notes",
                chunk_index=0,
                char_start=0,
                char_end=93,
            ),
            Chunk(
                text="ChromaDB stores dense embeddings and metadata so vector similarity queries can run locally.",
                doc_id="chroma_notes",
                chunk_index=0,
                char_start=0,
                char_end=91,
            ),
        ]
        indexer = RAGIndexer(collection_name="hyde_demo", persist_dir=str(demo_dir))
        indexer.index_chunks(sample_chunks)
        retriever = RAGRetriever(indexer._collection)

        query = "Why does embedding a hypothetical answer help retrieval?"
        results = hyde_retrieve(query=query, retriever=retriever, k=2, use_both=True)
        print("\n=== HyDE Retrieval Results ===")
        for item in results:
            print(f"  - [{item.doc_id}] score={item.score}: {item.text}")
    finally:
        shutil.rmtree(demo_dir, ignore_errors=True)