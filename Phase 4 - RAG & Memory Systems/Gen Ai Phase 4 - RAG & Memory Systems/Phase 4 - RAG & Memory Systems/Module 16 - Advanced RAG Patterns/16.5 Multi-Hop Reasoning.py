import importlib.util
import json
import os
import shutil
import sys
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

openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
)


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
RetrievedChunk = _load_module15_symbol("15.4 The Retrieval Pipeline.py", "rag_15_4", "RetrievedChunk")

def extract_follow_up_queries(
    original_question: str,
    retrieved_context: str,
    answer_so_far: str,
    model: str | None = None,
) -> dict:
    """
    After a first retrieval round, ask the LLM via OpenRouter if additional queries
    are needed to fully answer the question.
    """
    response = openrouter_client.chat.completions.create(
        model=model or os.environ.get("OPENROUTER_CHAT_MODEL", "openai/gpt-4o-mini"),
        max_tokens=256,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": """Analyse whether the retrieved context fully answers the question.
If additional information is needed, return follow-up search queries.
Return JSON:
{"needs_more": true|false, "follow_up_queries": ["query1", "query2"]}""",
            },
            {
                "role": "user",
                "content": f"""Original question: {original_question}

Retrieved context:
{retrieved_context}

Partial answer: {answer_so_far}

Does the context fully answer the question? If not, what else needs to be retrieved?""",
            },
        ],
    )
    return json.loads(response.choices[0].message.content)

def multi_hop_rag(
    question: str,
    retriever: "RAGRetriever",
    max_hops: int = 3,
    k_per_hop: int = 3,
) -> dict:
    """
    Multi-hop RAG: iteratively retrieve and check if more context is needed.
    Hop 1: Retrieve for original question
    Hop 2+: Use LLM to decide if more retrieval is needed and what to search for
    """
    all_chunks: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    queries_used = [question]

    for hop in range(max_hops):
        current_query = queries_used[-1]
        new_chunks = retriever.retrieve(current_query, k=k_per_hop)
        for chunk in new_chunks:
            chunk_id = f"{chunk.doc_id}_{chunk.chunk_index}"
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                all_chunks.append(chunk)

        if hop == max_hops - 1:
            break  # last hop - skip follow-up check

        # Check if we need another hop
        context_so_far = "\n\n".join(c.text for c in all_chunks)
        check = extract_follow_up_queries(
            original_question=question,
            retrieved_context=context_so_far[:2000],  # truncate for the check
            answer_so_far="[not yet generated]",
        )
        if not check.get("needs_more") or not check.get("follow_up_queries"):
            break
        next_query = check["follow_up_queries"][0]
        queries_used.append(next_query)
        print(f" Hop {hop + 2}: searching for '{next_query}'")

    return {
        "chunks": all_chunks,
        "hops": len(queries_used),
        "queries_used": queries_used,
    }


if __name__ == "__main__":
    demo_dir = Path(__file__).resolve().parent / ".local_data" / "multihop_demo"
    shutil.rmtree(demo_dir, ignore_errors=True)
    demo_dir.mkdir(parents=True, exist_ok=True)
    try:
        sample_chunks = [
            Chunk(
                text="Project Aurora is led by Dr. Maya Lin and uses the VectorCore database.",
                doc_id="org_chart",
                chunk_index=0,
                char_start=0,
                char_end=72,
            ),
            Chunk(
                text="VectorCore requires at least 16 GB of RAM and uses HNSW indexing by default.",
                doc_id="vectorcore_specs",
                chunk_index=0,
                char_start=0,
                char_end=76,
            ),
            Chunk(
                text="Project Beacon focuses on speech recognition with Whisper.",
                doc_id="beacon_notes",
                chunk_index=0,
                char_start=0,
                char_end=58,
            ),
        ]
        indexer = RAGIndexer(collection_name="multihop_demo", persist_dir=str(demo_dir))
        indexer.index_chunks(sample_chunks)
        retriever = RAGRetriever(indexer._collection)

        question = "How much RAM does the database used by Project Aurora require?"
        result = multi_hop_rag(question, retriever=retriever, max_hops=3, k_per_hop=1)
        print("=== Multi-Hop RAG Results ===")
        print(f"Hops used    : {result['hops']}")
        print(f"Queries used : {result['queries_used']}")
        for chunk in result["chunks"]:
            print(f"  - [{chunk.doc_id}] score={chunk.score}: {chunk.text}")
    finally:
        shutil.rmtree(demo_dir, ignore_errors=True)