"""Lab 3 — Evaluate the RAG bot with keyword recall, refusal, groundedness."""

import json
import subprocess
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
BASE = HERE
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "lab3_evals"))

from utils import page_header, show_source, env_warning, footer

load_dotenv()

st.set_page_config(page_title="Lab 3 · Evals", page_icon="🧪", layout="wide")

page_header(
    "DAY 2A · HANDS-ON 3",
    "Lab 3 · Evaluating the RAG Bot",
    "Three metrics across an eval set: keyword recall, refusal detection, and LLM-as-judge groundedness.",
)
env_warning()

st.info(
    " **The most important exercise:** run the eval suite twice without changing anything. "
    "Watch the LLM-as-judge scores drift ±10%. This is the non-determinism Day 2A · 26 warned you about."
)

# ----- RUN -----
st.subheader("Run the eval suite")

col_run, col_n = st.columns([2, 1])
with col_run:
    if st.button("▶ Run all eval cases", type="primary"):
        with st.spinner("Running eval suite — this calls the LLM many times…"):
            result = subprocess.run(
                [sys.executable, str(BASE / "lab3_evals" / "eval_rag.py")],
                capture_output=True, text=True, timeout=300,
                cwd=str(BASE / "lab3_evals"),
            )
        if result.returncode == 0:
            st.success("Eval suite completed.")
            st.code(result.stdout, language="text")
        else:
            st.error("Eval suite failed:")
            st.code(result.stderr[-2000:], language="text")

with col_n:
    st.markdown("**Useful exercises:**")
    st.markdown(
        "- Run **twice** to see judge variance\n"
        "- **Edit** `eval_rag.py` to add your own cases\n"
        "- **Break** a prompt and verify the suite catches it\n"
        "- **Fix** a failing case and re-run"
    )

# ----- SHOW THE EVAL CASES -----
st.markdown("---")
st.subheader("Current eval cases")

eval_file = BASE / "lab3_evals" / "eval_rag.py"
if eval_file.exists():
    src = eval_file.read_text(encoding="utf-8")
    # Heuristic: find the EVAL_CASES list
    if "EVAL_CASES" in src:
        st.caption("From `eval_rag.py` — edit the EVAL_CASES list to add your subject's questions")
        # Find the block
        start = src.find("EVAL_CASES")
        if start >= 0:
            end = src.find("]", start)
            while end >= 0 and src.count("[", start, end) > src.count("]", start, end):
                end = src.find("]", end + 1)
            if end >= 0:
                st.code(src[start:end + 1], language="python")
    else:
        st.warning("Could not locate EVAL_CASES in eval_rag.py — view source below")

# ----- METRICS EXPLAINED -----
st.markdown("---")
st.subheader("What the three metrics mean")

m1, m2, m3 = st.columns(3)
with m1:
    st.markdown("**1. Keyword recall**")
    st.markdown(
        "Fraction of expected keywords appearing in the answer. "
        "Deterministic. Catches obvious misses. Limited — paraphrases get penalized."
    )
with m2:
    st.markdown("**2. Refusal detection**")
    st.markdown(
        "Did the bot say \"I don't know\" on out-of-corpus questions? "
        "Critical for production — without this, the bot confidently lies."
    )
with m3:
    st.markdown("**3. Groundedness (judge)**")
    st.markdown(
        "LLM scores 1-5: is the answer supported by retrieved chunks? "
        "Subjective. Re-run to see ±10% variance — the lesson of this lab."
    )

# ----- SOURCE -----
st.markdown("---")
show_source(BASE / "lab3_evals" / "eval_rag.py",label="Show eval_rag.py" )


with st.expander(" Teaching notes for this lab", expanded=False):
    st.markdown("""
**What this teaches:**
- Eval design as engineering discipline (Day 2A · slides 4-9)
- The LLM-as-judge pattern + its non-determinism (Day 2A · slides 18-26)
- Adversarial cases — what catches the failures normal cases miss

**Try this sequence:**
1. Run the suite. Note the scores.
2. Run it again — note how groundedness scores drift ±10%.
3. Now edit `lab2_rag/query_rag.py`: remove rule #1 from the grounding prompt.
4. Re-run the suite. Watch refusal rate drop on adversarial cases.
5. Add rule #1 back. Re-run. See it bounce back.

**The meta-lesson:** evals exist for exactly this kind of regression detection.
""")

footer("Lab 3 closes Day 2A. Day 2B is multi-agent, MCP, deployment, and the capstone.")
