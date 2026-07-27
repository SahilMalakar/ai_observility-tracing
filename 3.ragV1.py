from __future__ import annotations

import os
from pathlib import Path

import faiss
from dotenv import load_dotenv
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Configuration

PDF_PATH = Path("islr.pdf")

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

LLM_MODEL = "qwen/qwen3.6-27b"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 4



# Environment

def load_api_key() -> str:
    # Load and validate the API key before initializing the LLM.
    load_dotenv()

    os.environ["LANGSMITH_PROJECT"] = "simple RAG workflow"
    api_key = os.getenv("GROQ_API_KEY")


    if not api_key:
        raise EnvironmentError("GROQ_API_KEY not found in .env")

    return api_key



# PDF Processing

def read_pdf(pdf_path: Path) -> list[tuple[int, str]]:
    # Extract all readable text from the PDF while preserving page numbers.
    reader = PdfReader(str(pdf_path))
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()

        if text:
            pages.append((page_number, text))

    return pages


def chunk_pages(
    pages: list[tuple[int, str]],
) -> tuple[list[str], list[int]]:
    # Split large pages into retrieval-friendly chunks.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    chunks = []
    page_numbers = []

    for page_number, text in pages:
        for chunk in splitter.split_text(text):
            chunks.append(chunk)
            page_numbers.append(page_number)

    return chunks, page_numbers



# Embedding & Vector Index

def load_embedding_model() -> SentenceTransformer:
    # Load the embedding model once and reuse it for indexing and search.
    return SentenceTransformer(EMBEDDING_MODEL)


def build_index(
    texts: list[str],
    model: SentenceTransformer,
):
    # Convert document chunks into vectors and index them with FAISS.
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype("float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return index



# Retrieval

def retrieve_context(
    question: str,
    texts: list[str],
    page_numbers: list[int],
    model: SentenceTransformer,
    index,
    k: int = TOP_K,
) -> str:
    # Retrieve the most relevant chunks for the user's question.
    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    scores, indices = index.search(query_embedding, k)

    context = []

    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        context.append(
            f"[Page {page_numbers[idx]} | Score: {score:.3f}]\n{texts[idx]}"
        )

    return "\n\n".join(context)



# LLM Chain

def build_chain(api_key: str):
    # Build the RAG prompt and connect it with the Groq model.
    llm = ChatGroq(
        api_key=api_key,
        model=LLM_MODEL,
        temperature=0,
        reasoning_format="hidden",
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "Answer only from the provided context. "
                    "If the answer is not available, say you don't know."
                ),
            ),
            (
                "human",
                "Question: {question}\n\nContext:\n{context}",
            ),
        ]
    )

    return prompt | llm | StrOutputParser()



# Main

def main():
    # Execute the complete RAG pipeline for a single question.

    api_key = load_api_key()

    if not PDF_PATH.exists():
        raise FileNotFoundError(f"{PDF_PATH} does not exist.")

    print("Loading PDF...")
    pages = read_pdf(PDF_PATH)

    print("Creating chunks...")
    texts, page_numbers = chunk_pages(pages)

    print("Loading embedding model...")
    embedding_model = load_embedding_model()

    print("Building FAISS index...")
    index = build_index(texts, embedding_model)

    print("Initializing LLM...")
    chain = build_chain(api_key)

    print("\nRAG is ready!\n")

    question = input("Q: ").strip()

    context = retrieve_context(
        question=question,
        texts=texts,
        page_numbers=page_numbers,
        model=embedding_model,
        index=index,
    )

    answer = chain.invoke(
        {
            "question": question,
            "context": context,
        }
    )

    print(f"\nA: {answer}")


main()