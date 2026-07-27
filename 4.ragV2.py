from __future__ import annotations

import hashlib
import os
import pickle
from pathlib import Path

import faiss
from dotenv import load_dotenv
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from langsmith import traceable

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)
from langchain_core.output_parsers import StrOutputParser

from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter



# Configuration

PDF_PATH = Path("islr.pdf")

INDEX_DIR = Path("storage")
INDEX_FILE = INDEX_DIR / "faiss.index"
META_FILE = INDEX_DIR / "metadata.pkl"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "qwen/qwen3.6-27b"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 4



# Environment


load_dotenv()

os.environ["LANGSMITH_PROJECT"] = "traceable RAG Workflow"

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise EnvironmentError("GROQ_API_KEY not found.")



# Utility

def file_hash(path: Path) -> str:
    hasher = hashlib.md5()

    with open(path, "rb") as f:
        while True:
            chunk = f.read(8192)

            if not chunk:
                break

            hasher.update(chunk)

    return hasher.hexdigest()



# PDF

@traceable(name="load_pdf")
def read_pdf(pdf_path: Path):

    reader = PdfReader(str(pdf_path))

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = (page.extract_text() or "").strip()

        if text:
            pages.append(
                {
                    "page": page_number,
                    "text": text,
                }
            )

    return pages



# Chunking

@traceable(name="chunk_documents")
def chunk_documents(pages):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    chunks = []

    for page in pages:

        for chunk in splitter.split_text(page["text"]):

            chunks.append(
                {
                    "page": page["page"],
                    "text": chunk,
                }
            )

    return chunks



# Embedding

@traceable(name="load_embedding_model")
def load_embedding_model():

    return SentenceTransformer(EMBEDDING_MODEL)



# Build FAISS

@traceable(name="build_faiss_index")
def build_index(chunks, embedding_model):

    embeddings = embedding_model.encode(
        [c["text"] for c in chunks],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype("float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return index



# Load or Build


@traceable(name="build_or_load_index")
def build_or_load_index():

    INDEX_DIR.mkdir(exist_ok=True)

    pdf_md5 = file_hash(PDF_PATH)

    embedding_model = load_embedding_model()

    if INDEX_FILE.exists() and META_FILE.exists():

        with open(META_FILE, "rb") as f:
            metadata = pickle.load(f)

        if metadata["pdf_hash"] == pdf_md5:

            print("Loading existing FAISS index...")

            index = faiss.read_index(str(INDEX_FILE))

            return (
                embedding_model,
                index,
                metadata["chunks"],
            )

    print("Building new FAISS index...")

    pages = read_pdf(PDF_PATH)

    chunks = chunk_documents(pages)

    index = build_index(chunks, embedding_model)

    faiss.write_index(index, str(INDEX_FILE))

    with open(META_FILE, "wb") as f:

        pickle.dump(
            {
                "pdf_hash": pdf_md5,
                "chunks": chunks,
            },
            f,
        )

    return (
        embedding_model,
        index,
        chunks,
    )



# Retriever


@traceable(name="retrieve_context")
def retrieve(question, embedding_model, index, chunks):

    embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    scores, indices = index.search(embedding, TOP_K)

    docs = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        docs.append(
            {
                "page": chunks[idx]["page"],
                "score": float(score),
                "text": chunks[idx]["text"],
            }
        )

    return docs

@traceable(name="format_documents")
def format_docs(docs):

    output = []

    for doc in docs:

        output.append(
            f"[Page {doc['page']} | Score {doc['score']:.3f}]\n"
            f"{doc['text']}"
        )

    return "\n\n".join(output)



# LLM

@traceable(name="build_llm")
def build_llm(api_key):

    return ChatGroq(
        api_key=api_key,
        model=LLM_MODEL,
        temperature=0,
        reasoning_format="hidden",
    )



# Main

@traceable(name="pdf_rag_application")
def main():
    
    embedding_model, index, chunks = build_or_load_index()

    llm = build_llm(api_key)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "Answer only from the provided context. "
                    "If the answer is not present, say you don't know."
                ),
            ),
            (
                "human",
                "Question:\n{question}\n\nContext:\n{context}",
            ),
        ]
    )

    retriever = RunnableLambda(
        lambda question: retrieve(
            question,
            embedding_model,
            index,
            chunks,
        )
    )

    chain = (
        RunnableParallel(
            {
                "context": retriever | RunnableLambda(format_docs),
                "question": RunnablePassthrough(),
            }
        )
        | prompt
        | llm
        | StrOutputParser()
    )

    print("\nRAG Ready\n")

    question = input("Q: ").strip()

    answer = chain.invoke(
    question,
    config={
        "run_name": "pdf_rag_query",
        "tags": ["rag", "faiss", "pdf"],
        "metadata": {
            "llm": LLM_MODEL,
            "embedding_model": EMBEDDING_MODEL,
            "top_k": TOP_K,
            "chunk_size": CHUNK_SIZE,
            },
        },
    )

    print("\nA:", answer)


main()