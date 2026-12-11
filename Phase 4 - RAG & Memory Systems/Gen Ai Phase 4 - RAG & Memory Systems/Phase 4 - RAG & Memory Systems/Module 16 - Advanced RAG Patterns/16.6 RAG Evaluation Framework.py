import importlib.util
import json
import os
import shutil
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


RAGIndexer = _load_module15_symbol("15.3 Embedding and Indexing Pipeline.py", "rag_15_3", "RAGIndexer")
RAGRetriever = _load_module15_symbol("15.4 The Retrieval Pipeline.py", "rag_15_4", "RAGRetriever")
RAGPipeline = _load_module15_symbol("15.7 End-to-End RAG Pipeline.py", "rag_15_7", "RAGPipeline")

DEFAULT_CHAT_MODEL = "openai/gpt-4o-mini"


def resolve_chat_model(model: str | None) -> str:
    return model or os.environ.get("OPENROUTER_CHAT_MODEL", DEFAULT_CHAT_MODEL)


@dataclass
class RAGEvalResult:
    question: str
    answer: str
    context: str
    ground_truth: str
    faithfulness: float      # 0-1: answer supported by context
    answer_relevance: float  # 0-1: answer addresses the question
    context_recall: float    # 0-1: context contains ground truth info

def evaluate_faithfulness(answer: str, context: str, model: str | None = None) -> float:
    """
    Score how faithfully the answer is grounded in the context.
    1.0 = every claim in the answer is supported by context
    0.0 = answer contains claims not in context
    """
    response = openrouter_client.chat.completions.create(
        model=resolve_chat_model(model),
        max_tokens=128,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": """Score how faithfully the answer is grounded in the context.
Return JSON: {"score": <float 0.0-1.0>, "reason": "<one sentence>"}""",
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nAnswer:\n{answer}",
            },
        ],
    )
    data = json.loads(response.choices[0].message.content)
    return float(data.get("score", 0.0))

def evaluate_answer_relevance(question: str, answer: str, model: str | None = None) -> float:
    """Score how well the answer addresses the question."""
    response = openrouter_client.chat.completions.create(
        model=resolve_chat_model(model),
        max_tokens=128,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": 'Score how well the answer addresses the question. Return JSON: {"score": <float 0.0-1.0>, "reason": "<one sentence>"}',
            },
            {
                "role": "user",
                "content": f"Question: {question}\n\nAnswer: {answer}",
            },
        ],
    )
    data = json.loads(response.choices[0].message.content)
    return float(data.get("score", 0.0))

def evaluate_context_recall(context: str, ground_truth: str, model: str | None = None) -> float:
    """Score whether the context contains the key information from ground truth."""
    response = openrouter_client.chat.completions.create(
        model=resolve_chat_model(model),
        max_tokens=128,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": 'Score how much of the ground truth information is present in the context. Return JSON: {"score": <float 0.0-1.0>, "reason": "<one sentence>"}',
            },
            {
                "role": "user",
                "content": f"Ground truth: {ground_truth}\n\nContext: {context}",
            },
        ],
    )
    data = json.loads(response.choices[0].message.content)
    return float(data.get("score", 0.0))

def run_rag_eval(test_cases: list[dict], pipeline: "RAGPipeline") -> list[RAGEvalResult]:
    """
    Run evaluation across a test set.
    Each test case: {"question": str, "ground_truth": str}
    """
    results = []
    for case in test_cases:
        output = pipeline.query(case["question"])
        sources = output.get("sources", [])
        context = "\n\n".join(
            source.get("text") or source.get("doc_id", "")
            for source in sources
        )
        faithfulness = evaluate_faithfulness(output["answer"], context)
        answer_relevance = evaluate_answer_relevance(case["question"], output["answer"])
        context_recall = evaluate_context_recall(context, case["ground_truth"])

        results.append(RAGEvalResult(
            question=case["question"],
            answer=output["answer"],
            context=context,
            ground_truth=case["ground_truth"],
            faithfulness=faithfulness,
            answer_relevance=answer_relevance,
            context_recall=context_recall,
        ))
    return results

def print_eval_report(results: list[RAGEvalResult]) -> None:
    print(f"{'Metric':<22}{'Mean':>8}{'Min':>8}{'Max':>8}")
    print("-" * 50)
    for metric in ["faithfulness", "answer_relevance", "context_recall"]:
        scores = [getattr(r, metric) for r in results]
        print(f"{metric:<22}{sum(scores)/len(scores):>8.3f}{min(scores):>8.3f}{max(scores):>8.3f}")
    print(f"\nTotal evaluated: {len(results)} questions")


if __name__ == "__main__":
    demo_dir = Path(__file__).resolve().parent / ".local_data" / "rag_eval_demo"
    shutil.rmtree(demo_dir, ignore_errors=True)
    demo_dir.mkdir(parents=True, exist_ok=True)
    try:
        indexer = RAGIndexer(collection_name="rag_eval_demo", persist_dir=str(demo_dir))
        retriever = RAGRetriever(indexer._collection)
        pipeline = RAGPipeline(indexer=indexer, retriever=retriever, final_k=2)

        pipeline.add_documents(
            texts=[
                "RAG reduces hallucinations by grounding LLM answers in retrieved documents.",
                "Reciprocal Rank Fusion combines multiple ranked lists using 1 / (k + rank).",
            ],
            doc_ids=["rag-doc", "rrf-doc"],
            strategy="recursive",
            chunk_size=180,
            overlap=20,
        )

        test_cases = [
            {
                "question": "How does RAG reduce hallucinations?",
                "ground_truth": "RAG grounds LLM answers in retrieved documents.",
            },
            {
                "question": "What formula does Reciprocal Rank Fusion use?",
                "ground_truth": "Reciprocal Rank Fusion uses 1 / (k + rank).",
            },
        ]

        eval_results = run_rag_eval(test_cases, pipeline)
        print("=== RAG Evaluation Report ===")
        print_eval_report(eval_results)
    finally:
        shutil.rmtree(demo_dir, ignore_errors=True)