"""
FDP Agentic AI — Unified Streamlit App
========================================

Single multi-page Streamlit app that hosts all three labs and all four
capstone reference solutions. Faculty can run each agent in-browser,
see the LangGraph topology, and view the source.

Run:
    cd code/streamlit_app
    streamlit run Home.py
"""
import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()


# Make the parent code/ directory importable so pages can reach the labs
BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

st.set_page_config(
    page_title="FDP Agentic AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----- THEME -----
NAVY = "#1E2761"
ACCENT = "#F2A65A"
ICE = "#EFF4FB"

st.markdown(f"""
<style>
  .stApp {{ background: white; }}
  h1, h2, h3 {{ color: {NAVY}; font-family: 'Cambria', Georgia, serif; }}
  .kicker {{
    color: {ACCENT}; font-weight: 700; font-size: 0.9rem;
    letter-spacing: 0.15em; text-transform: uppercase;
  }}
  .lab-card {{
    border: 1px solid #E5E7EB; border-radius: 10px;
    padding: 1.2rem 1.5rem; margin-bottom: 0.8rem;
    background: white; transition: border-color 0.2s, box-shadow 0.2s;
  }}
  .lab-card:hover {{
    border-color: {ACCENT}; box-shadow: 0 4px 12px rgba(242,166,90,0.12);
  }}
  .lab-card h4 {{ margin: 0 0 0.4rem 0; color: {NAVY}; }}
  .lab-card .tag {{
    display: inline-block; padding: 0.15rem 0.5rem;
    border-radius: 4px; font-size: 0.75rem;
    background: {ICE}; color: {NAVY}; margin-right: 0.4rem;
    font-weight: 600;
  }}
  .lab-card .tag-cap {{ background: #FFF7ED; color: {ACCENT}; }}
  .status-pill {{
    display: inline-block; padding: 0.2rem 0.6rem;
    border-radius: 10px; font-size: 0.75rem; font-weight: 600;
  }}
  .status-ok {{ background: #D1FAE5; color: #065F46; }}
  .status-warn {{ background: #FEF3C7; color: #92400E; }}
  .status-err {{ background: #FEE2E2; color: #991B1B; }}
</style>
""", unsafe_allow_html=True)

# ============================================================
# HEADER
# ============================================================
st.markdown('<p class="kicker">FACULTY DEVELOPMENT PROGRAMME · UNIFIED APP</p>', unsafe_allow_html=True)
st.title("Building Production-Grade Agentic AI Systems")
st.markdown(
    "Run every lab and every capstone reference from a single interface. "
    "Type your inputs, see the agents work, and view the source for each."
)

# ============================================================
# ENVIRONMENT CHECK
# ============================================================
with st.expander("⚙ Environment check", expanded=False):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**GROQ_API_KEY**")
        if os.environ.get("GROQ_API_KEY"):
            st.markdown('<span class="status-pill status-ok">✓ Set</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="status-pill status-err">✗ Not set</span>', unsafe_allow_html=True)
            st.caption("Get a free key at console.groq.com and add to .env")

    with col2:
        st.markdown("**Python version**")
        v = sys.version_info
        ok = v >= (3, 10)
        cls = "status-ok" if ok else "status-err"
        st.markdown(f'<span class="status-pill {cls}">{v.major}.{v.minor}.{v.micro}</span>',
                    unsafe_allow_html=True)
        st.caption("3.10+ required")

    with col3:
        st.markdown("**Lab files**")
        labs_ok = all((BASE / d).exists() for d in
                      ["lab1_langgraph", "lab2_rag", "lab3_evals",
                       "capstone_references"])
        cls = "status-ok" if labs_ok else "status-err"
        label = "✓ Found" if labs_ok else "✗ Missing"
        st.markdown(f'<span class="status-pill {cls}">{label}</span>',
                    unsafe_allow_html=True)
        st.caption(f"Looking in {BASE}")

# ============================================================
# WHAT'S IN HERE
# ============================================================
st.markdown("---")

col_l, col_r = st.columns([2, 1])

with col_l:
    st.subheader("Hands-on Labs")
    st.caption("From Day 1 and Day 2. Each is a runnable LangGraph or RAG agent.")

    labs = [
        ("Lab 1 · LangGraph Research Agent",
         "Plan → Research → Synthesize. The 3-node agent that introduces State, Nodes, Edges.",
         ["Day 1A", "LangGraph"]),
        ("Lab 2 · RAG over Course Material",
         "Index your own .txt files, query them with grounded answers and citations.",
         ["Day 1B", "RAG"]),
        ("Lab 3 · Evaluations",
         "Run a 3-metric eval suite on the RAG bot. Watch the LLM-as-judge variance.",
         ["Day 2A", "Evals"]),
    ]
    for title, desc, tags in labs:
        tag_html = "".join(f'<span class="tag">{t}</span>' for t in tags)
        st.markdown(
            f'<div class="lab-card"><h4>{title}</h4><p>{desc}</p>{tag_html}</div>',
            unsafe_allow_html=True,
        )

    st.subheader("Capstone References")
    st.caption("Four worked reference solutions. Pick one to fork for your subject.")

    caps = [
        ("Option A · MCQ Generator",
         "Generate multiple-choice questions with answers, distractors, and learning objectives.",
         ["Day 2B", "Capstone"]),
        ("Option B · Doubt-Clearing Bot",
         "Grounded chatbot that answers from course material and refuses out-of-scope queries.",
         ["Day 2B", "Capstone"]),
        ("Option C · Lab Assistant",
         "Socratic helper that hints and checks code without giving the solution.",
         ["Day 2B", "Capstone"]),
        ("Option D · Code Autograder",
         "Grades Python submissions against hidden tests with rubric-based feedback.",
         ["Day 2B", "Capstone"]),
    ]
    for title, desc, tags in caps:
        tag_html = "".join(
            f'<span class="tag tag-cap">{t}</span>' if t == "Capstone"
            else f'<span class="tag">{t}</span>' for t in tags
        )
        st.markdown(
            f'<div class="lab-card"><h4>{title}</h4><p>{desc}</p>{tag_html}</div>',
            unsafe_allow_html=True,
        )

with col_r:
    st.subheader("Navigation")
    st.markdown(
        "Use the sidebar to jump between exercises. "
        "Each page lets you run the agent with custom inputs, view the graph, and inspect the source."
    )

    st.subheader("How to use this")
    st.markdown(
        """
        1. **Confirm environment** above — Groq key set, Python 3.10+
        2. **Start with Lab 1** if you're new — it's the smallest, fastest agent
        3. **Build up to your capstone** — fork the closest option, swap in your material
        4. **View source on every page** — the Streamlit app is also a code reference

        Each page has a *Show graph* toggle that renders the LangGraph topology
        as Mermaid, and a *Show source* toggle that displays the Python.
        """
    )

    st.subheader("Tips")
    st.markdown(
        """
        - First run of Lab 2 / capstones downloads the embedding model (~80 MB)
        - Groq free tier is ~30 requests/minute — slow down if you get 429s
        - Run multiple evals to see the judge non-determinism (Day 2A · 26)
        - For deployment beyond this FDP, see Day 2B slides 31-37
        """
    )

# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
st.caption(
    "FDP · Building Production-Grade Agentic AI Systems · "
    "Materials are yours to keep, adapt, and re-teach. Do good with them."
)
