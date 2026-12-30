"""Lab 1 — LangGraph Research Agent (3-node plan → research → synthesize)."""

import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Make the labs/ packages importable
HERE = Path(__file__).resolve().parent.parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "lab1_langgraph"))

from utils import page_header, show_source, show_graph, env_warning, footer

load_dotenv()

st.set_page_config(page_title="Lab 1 · LangGraph", page_icon="🔬", layout="wide")

page_header(
    "DAY 1A · HANDS-ON 1",
    "Lab 1 · LangGraph Research Agent",
    "Three nodes: plan → research → synthesize. The agent decomposes a question, answers each part, and combines the findings.",
)
env_warning()

# ----- INPUT FORM -----
st.subheader("Ask the research agent")
col_input, col_options = st.columns([3, 1])
with col_input:
    question = st.text_input(
        "Question",
        value="Why are transformers better than RNNs for handling long context?",
        help="The agent will decompose this into sub-questions and answer each.",
    )
with col_options:
    show_trace = st.checkbox("Show node trace", value=True,
                             help="See each node's contribution to state")

# ----- RUN -----
if st.button("Run agent", type="primary"):
    if not question.strip():
        st.warning("Type a question first.")
    else:
        try:
            # Lazy import to avoid loading models on page open
            from lab1_langgraph.research_agent import graph, ResearchState  # noqa: E402
        except Exception as e:
            st.error(f"Could not import lab 1: {e}")
            st.stop()

        initial: ResearchState = {
            "question": question,
            "sub_queries": [],
            "findings": [],
            "answer": "",
        }

        # Stream mode shows each node as it completes
        progress = st.progress(0.0, text="Starting…")
        traces = {}

        if show_trace:
            step = 0
            for event in graph.stream(initial, stream_mode="updates"):
                step += 1
                for node_name, update in event.items():
                    traces[node_name] = update
                    progress.progress(min(step / 3, 1.0), text=f"Node: {node_name}")
            progress.empty()

            # Render trace
            st.subheader("Node trace")
            if "plan" in traces:
                with st.expander("① plan — decomposed into sub-queries", expanded=True):
                    for i, q in enumerate(traces["plan"].get("sub_queries", []), 1):
                        st.markdown(f"{i}. {q}")
            if "research" in traces:
                with st.expander("② research — findings per sub-query", expanded=False):
                    for i, f in enumerate(traces["research"].get("findings", []), 1):
                        st.markdown(f"**Finding {i}:**")
                        st.markdown(f)
                        st.markdown("---")
            if "synthesize" in traces:
                st.subheader("③ synthesize — final answer")
                st.markdown(traces["synthesize"].get("answer", "(empty)"))
        else:
            # One-shot invoke
            with st.spinner("Running graph…"):
                result = graph.invoke(initial)
            progress.empty()
            st.subheader("Answer")
            st.markdown(result["answer"])
            with st.expander("Show sub-queries and findings", expanded=False):
                for i, (q, f) in enumerate(zip(result["sub_queries"], result["findings"]), 1):
                    st.markdown(f"**Sub-query {i}:** {q}")
                    st.markdown(f)
                    st.markdown("---")

# ----- GRAPH & SOURCE -----
st.markdown("---")
show_graph("""
graph TD
    START --> plan
    plan --> research
    research --> synthesize
    synthesize --> END
""")

show_source(BASE / "lab1_langgraph" / "research_agent.py")

# ----- TEACHING NOTES -----
with st.expander("📚 Teaching notes for this lab", expanded=False):
    st.markdown("""
**What this teaches:**
- TypedDict state
- Plain Python functions as nodes
- Linear edge wiring with `add_edge`
- The `messages → message` (chatbot) vs `state → state'` (agent) mental model

**Try modifying:**
- Change the planner prompt to generate 5 sub-queries instead of 3
- Add a `critique` node between research and synthesize
- Add a conditional edge — if critique score < 3, loop back to plan

**Common issues:**
- `KeyError: GROQ_API_KEY` → check your `.env` file
- `ModuleNotFoundError: langgraph` → `pip install -r requirements.txt`
- `429 Too Many Requests` → Groq free-tier rate limit; wait 60s
""")

footer("Next: Lab 2 indexes your own course material with RAG.")
