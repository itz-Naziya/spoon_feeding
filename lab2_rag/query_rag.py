"""
Lab 2 (Part B): Query the RAG System
=====================================

Goal: Take a user question, retrieve relevant chunks, and have the LLM
answer using ONLY those chunks. This is the RETRIEVAL + GENERATION half.

This lab teaches:
  - Similarity search vs. MMR (Maximal Marginal Relevance)
  - The "stuff" prompt pattern: dump retrieved chunks into the prompt
  - Why grounding instructions matter ("answer only from context")
  - How to display sources - the difference between a chatbot and a tool

Run this AFTER build_rag.py has indexed the corpus.
"""

import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

PERSIST_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "education_corpus"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 4  # how many chunks to retrieve

# Grounding prompt - this single string is the difference between a
# hallucinating chatbot and a trustworthy domain tool.
GROUNDED_SYSTEM_PROMPT = """You are a helpful tutor. Answer the user's question
using ONLY the information provided in the CONTEXT below. Follow these rules:

1. If the context does not contain the answer, say "I don't have enough
   information in the provided sources to answer that."
2. Do NOT use prior knowledge that contradicts or extends beyond the context.
3. Be concise. 3-6 sentences unless the question demands more.
4. After your answer, list the sources you actually used as: [Source: filename].
"""


def load_retriever():
    """Reconnect to the persisted Chroma collection."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(PERSIST_DIR),
    )
    # search_type="mmr" gives a more diverse set of chunks than "similarity"
    # — useful when your top results are all near-duplicates.
    return vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": TOP_K, "fetch_k": 20, "lambda_mult": 0.5},
    )


def format_context(docs):
    """Format retrieved chunks into a single string for the prompt."""
    return "\n\n---\n\n".join(
        f"[Chunk {i+1} | source: {d.metadata.get('source', 'unknown')}]\n{d.page_content}"
        for i, d in enumerate(docs)
    )


def answer(question: str, retriever, llm):
    """End-to-end: retrieve, format, generate, return answer + sources."""
    # 1. Retrieve
    retrieved = retriever.invoke(question)

    # 2. Build the prompt
    context = format_context(retrieved)
    user_msg = f"CONTEXT:\n{context}\n\nQUESTION: {question}"

    # 3. Generate
    response = llm.invoke([
        SystemMessage(content=GROUNDED_SYSTEM_PROMPT),
        HumanMessage(content=user_msg),
    ])

    return {
        "answer": response.content,
        "sources": [d.metadata.get("source", "unknown") for d in retrieved],
        "retrieved_chunks": retrieved,
    }
def answer_question(question: str, k: int = 4, search_type: str = "mmr") -> dict:
    """Wrapper expected by Lab_2_RAG.py Streamlit UI."""
    retriever = load_retriever()
    # Override retriever settings based on UI params
    retriever.search_type = search_type
    retriever.search_kwargs = {"k": k, "fetch_k": k * 5, "lambda_mult": 0.5}

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.1,
        api_key=os.environ["GROQ_API_KEY"],
    )

    result = answer(question, retriever, llm)

    return {
        "answer": result["answer"],
        "sources": list(set(result["sources"])),
        "chunks": [
            {
                "source": d.metadata.get("source", "unknown"),
                "content": d.page_content,
            }
            for d in result["retrieved_chunks"]
        ],
    }

def main():
    print("="*70)
    print("RAG QUERY INTERFACE  (type 'exit' to quit)")
    print("="*70)

    retriever = load_retriever()
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.1,  # low temp = stays close to retrieved facts
        api_key=os.environ["GROQ_API_KEY"],
    )

    # If a question was passed as CLI argument, answer it and exit
    import sys as _sys
    if len(_sys.argv) > 1:
        q = " ".join(_sys.argv[1:])
        result = answer(q, retriever, llm)
        print(f"\n--- ANSWER ---\n{result['answer']}")
        print(f"\n--- SOURCES USED ---")
        for src in set(result["sources"]):
            print(f"  • {src}")
        return

    while True:
        try:
            q = input("\nQuestion> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit"}:
            break

        result = answer(q, retriever, llm)

        print(f"\n--- ANSWER ---\n{result['answer']}")
        print(f"\n--- SOURCES USED ---")
        for src in set(result["sources"]):
            print(f"  • {src}")

        # Uncomment to inspect raw chunks (great for debugging retrieval)
        # print(f"\n--- RAW RETRIEVED CHUNKS ---")
        # for i, c in enumerate(result["retrieved_chunks"]):
        #     print(f"\n[{i+1}] {c.page_content[:200]}...")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# EXERCISES
# ---------------------------------------------------------------------------
# 1. Ask a question whose answer is NOT in your corpus. Does the system
#    correctly refuse, or does it hallucinate? Tune the system prompt
#    until it reliably refuses.
#
# 2. Compare search_type="similarity" vs "mmr". Find a question where the
#    answers differ. Why?
#
# 3. Set temperature=0.9 and re-ask the same question 5 times. Observe
#    answer drift. This is why eval is hard - your system is non-deterministic.
#
# 4. Add a re-ranker: retrieve TOP_K=20, then ask the LLM to score each
#    chunk 1-5 for relevance to the question, and only use the top 4.
#    Measure: does answer quality go up? Does latency? Does cost?


def answer_question(question: str, k: int = 4, search_type: str = "mmr") -> dict:
    """Wrapper expected by Lab_2_RAG.py Streamlit UI."""
    retriever = load_retriever()
    retriever.search_type = search_type
    if search_type == "mmr":
        retriever.search_kwargs = {"k": k, "fetch_k": k * 5, "lambda_mult": 0.5}
    else:
        retriever.search_kwargs = {"k": k}

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.1,
        api_key=os.environ["GROQ_API_KEY"],
    )

    result = answer(question, retriever, llm)

    return {
        "answer": result["answer"],
        "sources": list(set(result["sources"])),
        "chunks": [
            {
                "source": d.metadata.get("source", "unknown"),
                "content": d.page_content,
            }
            for d in result["retrieved_chunks"]
        ],
    }
