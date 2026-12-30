"""
Lab 2 (Part A): Build a RAG Pipeline
=====================================

Goal: Take a folder of text documents, chunk them properly, embed them,
and store them in a vector database. This is the INGESTION half of RAG.

This lab teaches:
  - Why chunking matters more than embedding choice (counterintuitively)
  - Recursive character splitting vs. naive fixed-window splitting
  - Local embeddings (free, no API) vs. hosted (OpenAI / Cohere)
  - ChromaDB as a "Postgres for vectors" - persistent, simple, free

Prerequisites:
  pip install langchain langchain-community langchain-chroma \\
              sentence-transformers chromadb pypdf
"""

import os
from pathlib import Path
from langchain_community.document_loaders import TextLoader, DirectoryLoader, PyPDFLoader
# from langchain.text_splitters import RecursiveCharacterTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_DIR = Path(__file__).parent / "data"
PERSIST_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "education_corpus"

# Chunking parameters - the single biggest lever in RAG quality.
# Larger chunks = more context per result but lower precision.
# Smaller chunks = high precision but fragmented context.
# 500-1000 chars with 10-15% overlap is a sane default for prose.
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

# Embedding model - all-MiniLM-L6-v2 is 80MB, runs on CPU, and is
# surprisingly competitive for English educational text.
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_documents():
    """Load all .txt and .pdf files from the data directory."""
    import glob as _glob
    print(f"\n[LOAD] Reading from {DATA_DIR}")
    docs = []

    # Load .txt files
    txt_files = list(DATA_DIR.glob("**/*.txt"))
    for txt_path in txt_files:
        txt_docs = TextLoader(str(txt_path)).load()
        docs.extend(txt_docs)
        print(f"   Loaded TXT: {txt_path.name} ({len(txt_docs)} docs)")

    # Load .pdf files
    pdf_files = list(DATA_DIR.glob("**/*.pdf"))
    for pdf_path in pdf_files:
        pdf_docs = PyPDFLoader(str(pdf_path)).load()
        docs.extend(pdf_docs)
        print(f"   Loaded PDF: {pdf_path.name} ({len(pdf_docs)} pages)")

    print(f"[LOAD] Loaded {len(docs)} documents total.")
    if not docs:
        raise FileNotFoundError(f"No .txt or .pdf files found in {DATA_DIR}")
    return docs


def chunk_documents(docs):
    """Split documents into chunks using recursive character splitting.

    Why "recursive"? It tries paragraph breaks first, then sentences, then
    words, then characters. This preserves semantic boundaries far better
    than a fixed-window splitter that cuts mid-sentence.
    """
    print(f"\n[CHUNK] Splitting (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],  # try these in order
        length_function=len,
    )
    chunks = splitter.split_documents(docs)
    print(f"[CHUNK] Produced {len(chunks)} chunks from {len(docs)} docs.")

    # Show a sample so participants see what chunks look like
    if chunks:
        print(f"\n[CHUNK] Sample chunk preview:")
        print(f"   Source: {chunks[0].metadata.get('source', 'unknown')}")
        print(f"   Length: {len(chunks[0].page_content)} chars")
        print(f"   Text:   {chunks[0].page_content[:200]}...")

    return chunks


def embed_and_store(chunks):
    """Embed chunks and persist them in ChromaDB."""
    print(f"\n[EMBED] Loading model: {EMBED_MODEL}")
    print("        (first run downloads ~80MB; cached after that)")
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    print(f"\n[STORE] Writing to ChromaDB at {PERSIST_DIR}")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(PERSIST_DIR),
    )
    print(f"[STORE] Persisted. Collection: {COLLECTION_NAME}")
    return vectorstore


if __name__ == "__main__":
    print("="*70)
    print("RAG INGESTION PIPELINE")
    print("="*70)

    docs = load_documents()
    if not docs:
        print(f"\nERROR: No .txt files found in {DATA_DIR}")
        print("Add some text files and rerun.")
        exit(1)

    chunks = chunk_documents(docs)
    vs = embed_and_store(chunks)

    print(f"\n{'='*70}")
    print(f"DONE. {len(chunks)} chunks indexed. Run query_rag.py to ask questions.")
    print(f"{'='*70}\n")


# ---------------------------------------------------------------------------
# EXERCISES
# ---------------------------------------------------------------------------
# 1. Change CHUNK_SIZE to 300 and rerun. Then query the same question in
#    query_rag.py with both indexes. Which gives better answers? Why?
#
# 2. Add a .pdf file to data/ and switch DirectoryLoader to load PDFs using
#    PyPDFLoader. What metadata is preserved? What's lost?
#
# 3. Replace HuggingFaceEmbeddings with a different model:
#    "BAAI/bge-small-en-v1.5" - notably better on benchmarks but 2x the size.
#    Re-embed and compare retrieval quality.
#
# 4. ADVANCED: Add custom metadata (subject, chapter, page) to each chunk
#    so you can filter searches: vs.similarity_search(q, filter={"subject": "ml"})
