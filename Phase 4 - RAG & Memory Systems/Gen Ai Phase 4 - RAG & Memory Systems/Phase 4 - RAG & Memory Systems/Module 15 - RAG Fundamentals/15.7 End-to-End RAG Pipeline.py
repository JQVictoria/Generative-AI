import os
import importlib.util
import shutil
import sys
import io
from contextlib import redirect_stdout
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


SCRIPT_DIR = Path(__file__).resolve().parent


def load_module(module_name: str, filename: str):
    path = SCRIPT_DIR / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Tidak dapat memuat {filename}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    with redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


INDEXING = load_module("rag_indexing_pipeline", "15.3 Embedding and Indexing Pipeline.py")
RETRIEVAL = load_module("rag_retrieval_pipeline", "15.4 The Retrieval Pipeline.py")
PROMPT = load_module("rag_prompt_builder", "15.5 Context Injection and Prompt Construction.py")
RERANKING = load_module("rag_reranking", "15.6 Reranking.py")
FIXED = load_module("rag_fixed_chunking", "15.2 Strategy 1.py")
RECURSIVE = load_module("rag_recursive_chunking", "15.2 Strategy 2.py")
SENTENCE = load_module("rag_sentence_chunking", "15.2 Strategy 3.py")

RAGIndexer = INDEXING.RAGIndexer
RAGRetriever = RETRIEVAL.RAGRetriever
RAGPromptBuilder = PROMPT.RAGPromptBuilder
retrieve_and_rerank = RERANKING.retrieve_and_rerank
fixed_char_chunk = FIXED.fixed_char_chunk
recursive_split = RECURSIVE.recursive_split
sentence_chunk = SENTENCE.sentence_chunk
Chunk = INDEXING.Chunk

openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
if not openrouter_api_key:
    raise RuntimeError("OPENROUTER_API_KEY belum disetel di file .env atau environment.")
openai_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
)

class RAGPipeline:
    """
    Complete RAG pipeline: index -> retrieve -> rerank -> generate.
    """
    def __init__(
        self,
        indexer: "RAGIndexer",
        retriever: "RAGRetriever",
        use_reranking: bool = False,
        first_pass_k: int = 10,
        final_k: int = 3,
    ):
        self.indexer = indexer
        self.retriever = retriever
        self.prompt_builder = RAGPromptBuilder()
        self.use_reranking = use_reranking
        self.first_pass_k = first_pass_k
        self.final_k = final_k

    def add_documents(
        self,
        texts: list[str],
        doc_ids: list[str],
        strategy: str = "recursive",
        **chunk_kwargs,
    ) -> None:
        """Chunk, embed, and index a list of documents."""
        all_chunks: list[Chunk] = []
        for text, doc_id in zip(texts, doc_ids):
            if strategy == "fixed":
                chunks = fixed_char_chunk(text, doc_id, **chunk_kwargs)
            elif strategy == "sentence":
                chunks = sentence_chunk(text, doc_id, **chunk_kwargs)
            else:
                chunks = recursive_split(text, doc_id, **chunk_kwargs)
            all_chunks.extend(chunks)
        self.indexer.index_chunks(all_chunks)

    def query(
        self,
        question: str,
        metadata_filter: dict | None = None,
        model: str = "openai/gpt-4o-mini",
    ) -> dict:
        """Full RAG query: retrieve -> (rerank) -> generate -> return."""
        # 1. Retrieve
        if self.use_reranking:
            chunks = retrieve_and_rerank(
                question,
                self.retriever,
                first_pass_k=self.first_pass_k,
                final_k=self.final_k,
            )
        else:
            chunks = self.retriever.retrieve(
                question, k=self.final_k, metadata_filter=metadata_filter
            )

        # 2. Build prompt
        system, user = self.prompt_builder.build(question, chunks)

        # 3. Generate
        response = openai_client.chat.completions.create(
            model=model,
            max_tokens=1024,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        answer = response.choices[0].message.content

        return {
            "question": question,
            "answer": answer,
            "sources": [
                {"doc_id": c.doc_id, "chunk_index": c.chunk_index,
                 "text": c.text, "score": c.score}
                for c in chunks
            ],
            "chunks_used": len(chunks),
        }


if __name__ == "__main__":
    demo_dir = SCRIPT_DIR / ".local_data" / "rag_e2e_demo"
    shutil.rmtree(demo_dir, ignore_errors=True)
    demo_dir.mkdir(parents=True, exist_ok=True)
    try:
        indexer = RAGIndexer("rag_demo", persist_dir=str(demo_dir))
        retriever = RAGRetriever(indexer._collection)
        pipeline = RAGPipeline(indexer=indexer, retriever=retriever)

        pipeline.add_documents(
            texts=[
                "RAG combines document retrieval with language model generation. "
                "It retrieves relevant context before generating an answer.",
                "Chunking splits long documents into smaller pieces for embedding. "
                "Sentence chunking keeps complete sentences together.",
            ],
            doc_ids=["rag-guide", "chunking-guide"],
            strategy="recursive",
            chunk_size=180,
            overlap=20,
        )

        result = pipeline.query("How does RAG use retrieved documents?")
        print("\nQuestion:", result["question"])
        print("Answer:", result["answer"])
        print("Chunks used:", result["chunks_used"])
        print("Sources:", [source["doc_id"] for source in result["sources"]])
    finally:
        shutil.rmtree(demo_dir, ignore_errors=True)