"""
Capstone Option A — MCQ Generator
===================================
LangGraph pipeline:
  START -> retrieve -> draft -> validate -> (retry or END)

State keys expected by Option_A_MCQ.py:
  topic, difficulty, count, chunks, mcqs_raw, mcqs, attempts, errors
"""

import os
import json
import re
from typing import TypedDict, List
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
COLLECTION_NAME = "mcq_corpus"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAX_RETRIES = 3

# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.4,
    api_key=os.environ["GROQ_API_KEY"],
)

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
class MCQState(TypedDict):
    topic: str
    difficulty: str
    count: int
    chunks: List[str]
    mcqs_raw: str
    mcqs: List[dict]
    attempts: int
    errors: List[str]


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def retrieve_node(state: MCQState) -> dict:
    """Retrieve relevant chunks from Chroma, or fall back to LLM knowledge."""
    chunks = []
    if DB_DIR.exists():
        try:
            embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
            vectorstore = Chroma(
                collection_name=COLLECTION_NAME,
                embedding_function=embeddings,
                persist_directory=str(DB_DIR),
            )
            docs = vectorstore.similarity_search(state["topic"], k=4)
            chunks = [d.page_content for d in docs]
            print(f"[RETRIEVE] Got {len(chunks)} chunks from index.")
        except Exception as e:
            print(f"[RETRIEVE] Index error: {e} — falling back to LLM knowledge.")
    else:
        print("[RETRIEVE] No index found — using LLM knowledge only.")

    return {"chunks": chunks}


def draft_node(state: MCQState) -> dict:
    """Ask the LLM to generate MCQs as a JSON array."""
    context_block = (
        "\n\n---\n\n".join(state["chunks"])
        if state["chunks"]
        else f"Use your knowledge about: {state['topic']}"
    )

    system = """You are an expert question author for university-level courses.
Generate multiple-choice questions strictly as a JSON array. No prose, no markdown fences.
Each element must have exactly these keys:
  question        : string
  options         : array of exactly 4 strings
  answer_index    : integer 0-3 (index of the correct option)
  explanation     : string (1-2 sentences explaining why the answer is correct)
  learning_objective : string (one sentence, e.g. "Student can explain X")
  difficulty      : string ("easy" | "medium" | "hard")

Output ONLY the JSON array. No other text."""

    user = f"""Generate {state['count']} {state['difficulty']} MCQ(s) on the topic: "{state['topic']}"

CONTEXT:
{context_block}"""

    response = llm.invoke([
        SystemMessage(content=system),
        HumanMessage(content=user),
    ])
    print(f"[DRAFT] Attempt {state['attempts'] + 1} — raw length: {len(response.content)}")
    return {"mcqs_raw": response.content, "attempts": state["attempts"] + 1}


def validate_node(state: MCQState) -> dict:
    """Parse and validate the JSON. Returns mcqs=[] on failure so we can retry."""
    raw = state["mcqs_raw"].strip()

    # Strip markdown fences if present
    raw = re.sub(r"^```[a-z]*\n?", "", raw)
    raw = re.sub(r"\n?```$", "", raw)
    raw = raw.strip()

    errors = list(state["errors"])

    try:
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError("Top-level JSON is not an array.")

        validated = []
        for i, item in enumerate(data):
            # Check required keys
            required = {"question", "options", "answer_index",
                        "explanation", "learning_objective", "difficulty"}
            missing = required - set(item.keys())
            if missing:
                raise ValueError(f"Item {i} missing keys: {missing}")
            if len(item["options"]) != 4:
                raise ValueError(f"Item {i} must have exactly 4 options.")
            if item["answer_index"] not in [0, 1, 2, 3]:
                raise ValueError(f"Item {i} answer_index must be 0-3.")
            validated.append(item)

        print(f"[VALIDATE] ✅ {len(validated)} MCQ(s) validated.")
        return {"mcqs": validated, "errors": errors}

    except (json.JSONDecodeError, ValueError) as e:
        msg = f"Attempt {state['attempts']}: {e}"
        print(f"[VALIDATE] ❌ {msg}")
        errors.append(msg)
        return {"mcqs": [], "errors": errors}


def should_retry(state: MCQState) -> str:
    """Conditional edge: retry draft if validation failed and under retry limit."""
    if state["mcqs"]:
        return "done"
    if state["attempts"] >= MAX_RETRIES:
        print(f"[VALIDATE] Max retries ({MAX_RETRIES}) reached.")
        return "done"
    return "retry"


# ---------------------------------------------------------------------------
# Build Graph
# ---------------------------------------------------------------------------
def build_graph():
    g = StateGraph(MCQState)
    g.add_node("retrieve", retrieve_node)
    g.add_node("draft", draft_node)
    g.add_node("validate", validate_node)

    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "draft")
    g.add_edge("draft", "validate")
    g.add_conditional_edges(
        "validate",
        should_retry,
        {"retry": "draft", "done": END},
    )
    return g.compile()


graph = build_graph()


# ---------------------------------------------------------------------------
# CLI test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    result = graph.invoke({
        "topic": "Binary search trees",
        "difficulty": "medium",
        "count": 2,
        "chunks": [],
        "mcqs_raw": "",
        "mcqs": [],
        "attempts": 0,
        "errors": [],
    })
    print(f"\nGenerated {len(result['mcqs'])} MCQ(s) in {result['attempts']} attempt(s).")
    print(json.dumps(result["mcqs"], indent=2))
