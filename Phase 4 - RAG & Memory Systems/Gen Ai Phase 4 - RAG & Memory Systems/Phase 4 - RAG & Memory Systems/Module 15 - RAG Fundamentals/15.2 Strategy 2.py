from dataclasses import dataclass
from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass
class Chunk:
    text: str
    doc_id: str
    chunk_index: int
    char_start: int = 0
    char_end: int = 0


def recursive_split(
    text: str,
    doc_id: str,
    chunk_size: int = 512,
    overlap: int = 64,
    separators: list[str] | None = None,
) -> list[Chunk]:
    """
    Split text using LangChain's RecursiveCharacterTextSplitter
    and return Chunk objects compatible with the rest of the pipeline.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=separators or ["\n\n", "\n", ". ", "! ", "? ", " ", ""],
    )

    split_texts = splitter.split_text(text)

    return [
        Chunk(
            text=c,
            doc_id=doc_id,
            chunk_index=i,
            char_start=0,
            char_end=len(c),
        )
        for i, c in enumerate(split_texts)
    ]


if __name__ == "__main__":
    text = """
RAG stands for Retrieval-Augmented Generation.
It combines a retriever and a generator. The retriever finds relevant
documents from a knowledge base. The generator uses those documents
to produce a grounded answer.

There are three main variants of RAG: naive RAG, advanced RAG, and
modular RAG. Each offers different trade-offs in complexity and quality.
"""

    chunks = recursive_split(text.strip(), "rag_doc", chunk_size=150, overlap=20)
    for c in chunks:
        print(f" Chunk {c.chunk_index} ({len(c.text)} chars): {c.text[:60]}...")