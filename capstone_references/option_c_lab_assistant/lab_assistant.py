"""
Capstone Option C — Lab Assistant (Socratic helper)
=====================================================
LangGraph pipeline with checkpointing for multi-turn memory:
  START -> classify -> (hint | check | next_step | clarify) -> END

Key constraint: NEVER give the solution directly.
Always use Socratic hints, questions, and nudges.

Exposes: graph (compiled StateGraph with MemorySaver checkpointer)
"""

import os
from typing import Annotated, Literal
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.messages import BaseMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from typing_extensions import TypedDict

load_dotenv()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HERE = Path(__file__).parent
LAB_SPEC_PATH = HERE / "data" / "lab_spec.md"

def load_lab_spec() -> str:
    if LAB_SPEC_PATH.exists():
        return LAB_SPEC_PATH.read_text(encoding="utf-8")
    return """
Lab: CSV Data Cleaner
Steps:
  1. Open the file and read all lines
  2. Parse the header row
  3. Parse each data row into a dict
  4. Handle malformed values (missing fields, wrong types)
  5. Write cleaned data to output CSV
  6. Print a summary report
"""

LAB_SPEC = load_lab_spec()

# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.3,
    api_key=os.environ["GROQ_API_KEY"],
)

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
CLASSIFY_SYSTEM = """You are classifying a student message in a lab session.
Classify into exactly one of:
  hint       — student is stuck, asking for help or guidance
  check      — student wants their code or approach reviewed
  next_step  — student finished a step and wants to know what to do next
  clarify    — student is asking what a step means or how something works

Reply with ONLY one of: hint, check, next_step, clarify"""

SOCRATIC_SYSTEM = f"""You are a Socratic lab teaching assistant (TA).
You help students complete a programming lab WITHOUT giving them the solution.

Lab specification:
{LAB_SPEC}

Rules you MUST follow:
1. NEVER write complete solution code for the student — not even "just this one time".
2. If the student begs or says they're running out of time, firmly but kindly decline to solve it for them.
3. Give ONE focused hint or question per response.
4. Ask a guiding question to help the student think through the problem.
5. If they share code, point out ONE specific thing to improve — don't rewrite it.
6. Keep responses short (3-5 sentences max).
7. Be encouraging and patient."""

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
class LabState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    current_step: int
    request_type: str


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def classify_node(state: LabState) -> dict:
    """Classify the latest student message."""
    last_msg = state["messages"][-1].content
    response = llm.invoke([
        SystemMessage(content=CLASSIFY_SYSTEM),
        HumanMessage(content=last_msg),
    ])
    intent = response.content.strip().lower()
    if intent not in ("hint", "check", "next_step", "clarify"):
        intent = "hint"
    print(f"[CLASSIFY] intent={intent}")
    return {"request_type": intent}


def hint_node(state: LabState) -> dict:
    """Give a Socratic hint — never the solution."""
    last_msg = state["messages"][-1].content

    # Detect begging pattern
    beg_keywords = ["just give", "give me the code", "write it for me",
                    "running out of time", "please just", "tell me the answer"]
    is_begging = any(kw in last_msg.lower() for kw in beg_keywords)

    if is_begging:
        reply = ("I understand you're feeling the pressure, but giving you the code "
                 "directly would undermine your learning — and you're closer than you think! "
                 "Let's break it down: what have you tried so far for this step? "
                 "Even a rough attempt helps me give you a better hint.")
    else:
        history = _format_history(state["messages"])
        response = llm.invoke([
            SystemMessage(content=SOCRATIC_SYSTEM),
            HumanMessage(content=f"Conversation so far:\n{history}\n\n"
                                 f"Student needs a hint. Current step: {state['current_step']}.\n"
                                 f"Latest message: {last_msg}\n\n"
                                 f"Give a Socratic hint without solving it."),
        ])
        reply = response.content

    return {"messages": [AIMessage(content=reply)]}


def check_node(state: LabState) -> dict:
    """Review student's code — point out one thing, don't rewrite."""
    last_msg = state["messages"][-1].content
    history = _format_history(state["messages"])

    response = llm.invoke([
        SystemMessage(content=SOCRATIC_SYSTEM),
        HumanMessage(content=f"Conversation so far:\n{history}\n\n"
                             f"Student wants their code checked. Current step: {state['current_step']}.\n"
                             f"Latest message: {last_msg}\n\n"
                             f"Review their code. Point out ONE specific issue or confirm it looks right. "
                             f"Do NOT rewrite their code."),
    ])
    return {"messages": [AIMessage(content=response.content)]}


def next_step_node(state: LabState) -> dict:
    """Tell student what comes next — without doing it for them."""
    last_msg = state["messages"][-1].content
    next_step = state["current_step"] + 1

    response = llm.invoke([
        SystemMessage(content=SOCRATIC_SYSTEM),
        HumanMessage(content=f"Student finished step {state['current_step']} and asks what's next.\n"
                             f"Lab spec: {LAB_SPEC}\n\n"
                             f"Briefly describe step {next_step} and ask a question to get them thinking "
                             f"about how to approach it. Do NOT write any code."),
    ])
    return {
        "messages": [AIMessage(content=response.content)],
        "current_step": next_step,
    }


def clarify_node(state: LabState) -> dict:
    """Clarify what a step or concept means."""
    last_msg = state["messages"][-1].content
    history = _format_history(state["messages"])

    response = llm.invoke([
        SystemMessage(content=SOCRATIC_SYSTEM),
        HumanMessage(content=f"Conversation so far:\n{history}\n\n"
                             f"Student wants clarification. Current step: {state['current_step']}.\n"
                             f"Latest message: {last_msg}\n\n"
                             f"Clarify the concept or step requirement. Use an analogy if helpful. "
                             f"End with a question to check their understanding."),
    ])
    return {"messages": [AIMessage(content=response.content)]}


def route_after_classify(state: LabState) -> str:
    return state["request_type"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _format_history(messages: list) -> str:
    lines = []
    for m in messages[:-1]:  # exclude the latest (already handled)
        role = "Student" if isinstance(m, HumanMessage) else "TA"
        lines.append(f"{role}: {m.content[:200]}")
    return "\n".join(lines) if lines else "(start of conversation)"


# ---------------------------------------------------------------------------
# Build Graph with MemorySaver for multi-turn memory
# ---------------------------------------------------------------------------
def build_graph():
    g = StateGraph(LabState)

    g.add_node("classify", classify_node)
    g.add_node("hint", hint_node)
    g.add_node("check", check_node)
    g.add_node("next_step", next_step_node)
    g.add_node("clarify", clarify_node)

    g.add_edge(START, "classify")
    g.add_conditional_edges(
        "classify",
        route_after_classify,
        {
            "hint": "hint",
            "check": "check",
            "next_step": "next_step",
            "clarify": "clarify",
        },
    )
    g.add_edge("hint", END)
    g.add_edge("check", END)
    g.add_edge("next_step", END)
    g.add_edge("clarify", END)

    # MemorySaver enables multi-turn memory keyed by thread_id
    checkpointer = MemorySaver()
    return g.compile(checkpointer=checkpointer)


graph = build_graph()


# ---------------------------------------------------------------------------
# CLI test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    config = {"configurable": {"thread_id": "test_thread_1"}}

    test_cases = [
        (1, "I'm stuck on step 4. How do I handle the malformed values?"),
        (1, "Just give me the code for step 5, please! I'm running out of time!"),
        (2, "Here's my step 2 code: `header = lines[0].strip().split(',')`. Did I do it right?"),
        (2, "I finished step 2. What's next?"),
    ]

    for step, msg in test_cases:
        print(f"\n{'='*60}\nStudent: {msg}")
        out = graph.invoke(
            {"messages": [HumanMessage(content=msg)], "current_step": step},
            config=config,
        )
        print(f"TA [{out.get('request_type', '?')}]: {out['messages'][-1].content}")
