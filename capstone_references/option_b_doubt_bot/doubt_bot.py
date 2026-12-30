"""
Capstone Option B — Doubt-Clearing Bot
========================================
LangGraph pipeline:
  START -> classify -> (retrieve | refuse | clarify)
        -> grade -> answer -> END

Exposes: ask(question: str) -> {"answer": str, "citations": list[str]}
"""

import os
from typing import TypedDict, List, Literal
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langgraph.graph import StateGraph, START, END

load_dotenv()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HERE = Path(__file__).parent
DATA_DIR = HERE / "data"
DB_DIR = HERE / "chroma_db"
COLLECTION_NAME = "doubt_corpus"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.1,
    api_key=os.environ["GROQ_API_KEY"],
)

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
CLASSIFY_SYSTEM = """You are a router for a student doubt-clearing bot.
Your corpus covers: TCP/IP networking, sorting algorithms, hash tables, and data structures.

Classify the student question into exactly one of:
  in_scope      — question is about a topic in the corpus
  out_of_scope  — question is about something not in the corpus
  clarify       — question is too vague to answer (e.g. "explain it", "what is this?")

Reply with ONLY one of the three labels. No explanation."""

GRADE_SYSTEM = """You are a relevance grader. Given a student question and a retrieved chunk,
reply with ONLY 'yes' if the chunk is relevant to answering the question, or 'no' if not."""

ANSWER_SYSTEM = """You are a helpful teaching assistant. Answer the student's question
using ONLY the provided context chunks. Follow these rules:
1. If context does not contain the answer, say "I don't have enough information in my sources."
2. Be concise — 3-5 sentences unless more detail is clearly needed.
3. After your answer, you may refer to sources as [Source: filename]."""

REFUSE_MSG = ("That question is outside the topics I cover (TCP/IP, sorting, hash tables, "
              "data structures). Please ask your instructor or check a general resource.")

CLARIFY_MSG = ("Your question is a bit vague — could you give more context? "
               "For example: which topic or concept are you asking about?")

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
class DoubtState(TypedDict):
    question: str
    intent: Literal["in_scope", "out_of_scope", "clarify", ""]
    chunks: List[str]
    sources: List[str]
    answer: str
    citations: List[str]


# ---------------------------------------------------------------------------
# Retriever (lazy-loaded)
# ---------------------------------------------------------------------------
_retriever = None

def get_retriever():
    global _retriever
    if _retriever is not None:
        return _retriever
    if not DB_DIR.exists():
        return None
    try:
        embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
        vectorstore = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=str(DB_DIR),
        )
        _retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
        return _retriever
    except Exception as e:
        print(f"[RETRIEVER] Error: {e}")
        return None


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def classify_node(state: DoubtState) -> dict:
    """Classify intent: in_scope / out_of_scope / clarify."""
    response = llm.invoke([
        SystemMessage(content=CLASSIFY_SYSTEM),
        HumanMessage(content=state["question"]),
    ])
    intent = response.content.strip().lower()
    if intent not in ("in_scope", "out_of_scope", "clarify"):
        intent = "in_scope"  # default to attempting an answer
    print(f"[CLASSIFY] intent={intent}")
    return {"intent": intent}


def retrieve_node(state: DoubtState) -> dict:
    """Retrieve relevant chunks using vector search."""
    retriever = get_retriever()
    if retriever is None:
        print("[RETRIEVE] No index — will use LLM knowledge.")
        return {"chunks": [], "sources": []}
    try:
        docs = retriever.invoke(state["question"])
        chunks = [d.page_content for d in docs]
        sources = [d.metadata.get("source", "unknown") for d in docs]
        print(f"[RETRIEVE] Got {len(chunks)} chunks.")
        return {"chunks": chunks, "sources": sources}
    except Exception as e:
        print(f"[RETRIEVE] Error: {e}")
        return {"chunks": [], "sources": []}


def grade_node(state: DoubtState) -> dict:
    """Filter chunks — keep only those relevant to the question."""
    if not state["chunks"]:
        return {"chunks": [], "sources": []}

    kept_chunks, kept_sources = [], []
    for chunk, source in zip(state["chunks"], state["sources"]):
        response = llm.invoke([
            SystemMessage(content=GRADE_SYSTEM),
            HumanMessage(content=f"Question: {state['question']}\n\nChunk: {chunk[:500]}"),
        ])
        verdict = response.content.strip().lower()
        if verdict.startswith("yes"):
            kept_chunks.append(chunk)
            kept_sources.append(source)

    print(f"[GRADE] Kept {len(kept_chunks)}/{len(state['chunks'])} chunks.")
    return {"chunks": kept_chunks, "sources": kept_sources}


def answer_node(state: DoubtState) -> dict:
    """Generate grounded answer from kept chunks."""
    if state["chunks"]:
        context = "\n\n---\n\n".join(
            f"[Source: {src}]\n{chunk}"
            for chunk, src in zip(state["chunks"], state["sources"])
        )
        user_msg = f"CONTEXT:\n{context}\n\nQUESTION: {state['question']}"
    else:
        # No index or no relevant chunks — use LLM knowledge with grounding warning
        user_msg = (f"Answer from your knowledge: {state['question']}\n\n"
                    "(No corpus context available — answer carefully.)")

    response = llm.invoke([
        SystemMessage(content=ANSWER_SYSTEM),
        HumanMessage(content=user_msg),
    ])
    citations = list(set(state["sources"])) if state["sources"] else []
    return {"answer": response.content, "citations": citations}


def refuse_node(state: DoubtState) -> dict:
    """Return a polite out-of-scope refusal."""
    return {"answer": REFUSE_MSG, "citations": []}


def clarify_node(state: DoubtState) -> dict:
    """Ask the student to clarify their vague question."""
    return {"answer": CLARIFY_MSG, "citations": []}


def route_after_classify(state: DoubtState) -> str:
    """Conditional edge after classify."""
    return state["intent"]  # "in_scope" | "out_of_scope" | "clarify"


# ---------------------------------------------------------------------------
# Build Graph
# ---------------------------------------------------------------------------
def build_graph():
    g = StateGraph(DoubtState)

    g.add_node("classify", classify_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("grade", grade_node)
    g.add_node("answer", answer_node)
    g.add_node("refuse", refuse_node)
    g.add_node("clarify", clarify_node)

    g.add_edge(START, "classify")
    g.add_conditional_edges(
        "classify",
        route_after_classify,
        {
            "in_scope": "retrieve",
            "out_of_scope": "refuse",
            "clarify": "clarify",
        },
    )
    g.add_edge("retrieve", "grade")
    g.add_edge("grade", "answer")
    g.add_edge("answer", END)
    g.add_edge("refuse", END)
    g.add_edge("clarify", END)

    return g.compile()


graph = build_graph()


# ---------------------------------------------------------------------------
# Public API — called by Option_B_Doubt_Bot.py
# ---------------------------------------------------------------------------
def ask(question: str) -> dict:
    """
    Main entry point.
    Returns {"answer": str, "citations": list[str]}
    """
    result = graph.invoke({
        "question": question,
        "intent": "",
        "chunks": [],
        "sources": [],
        "answer": "",
        "citations": [],
    })
    return {
        "answer": result["answer"],
        "citations": result.get("citations", []),
    }


# ---------------------------------------------------------------------------
# CLI test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    test_questions = [
        "What is TCP slow start and how does cwnd grow?",
        "Who won the Champions League last year?",
        "explain it",
    ]
    for q in test_questions:
        print(f"\n{'='*60}\nQ: {q}")
        out = ask(q)
        print(f"A: {out['answer']}")
        if out["citations"]:
            print(f"Sources: {out['citations']}")
