"""Capstone Option A — MCQ Generator."""

import json
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
BASE = HERE
OPT_DIR = BASE / "capstone_references" / "option_a_mcq"
sys.path.insert(0, str(OPT_DIR))

from utils import page_header, show_source, show_graph, env_warning, footer

load_dotenv()

st.set_page_config(page_title="Option A · MCQ", page_icon="📝", layout="wide")

page_header(
    "CAPSTONE · OPTION A",
    "Option A · MCQ Generator",
    "Generate multiple-choice questions with answers, distractors, and learning objectives — grounded in your course material.",
)
env_warning()

# ----- DATA STATUS -----
data_dir = OPT_DIR / "data"
files = list(data_dir.glob("*.txt")) if data_dir.exists() else []
c1, c2, c3 = st.columns(3)
c1.metric("Corpus files", len(files))
c2.metric("Total chars", f"{sum(p.stat().st_size for p in files):,}" if files else "0")
c3.metric("Index built?", "Yes" if (OPT_DIR / "chroma_db").exists() else "No (first run)")

with st.expander("Files in corpus", expanded=False):
    for f in files:
        st.markdown(f"- `{f.name}` ({f.stat().st_size:,} chars)")

# ----- INPUT FORM -----
st.markdown("---")
st.subheader("Generate MCQs")

col_q, col_diff, col_n = st.columns([3, 1, 1])
with col_q:
    topic = st.text_input("Topic", value="TCP slow start", help="Any topic from the indexed corpus")
with col_diff:
    difficulty = st.selectbox("Difficulty", ["easy", "medium", "hard"], index=1)
with col_n:
    count = st.number_input("Count", min_value=1, max_value=5, value=3)

if st.button("Generate MCQs", type="primary"):
    try:
        from mcq_generator import graph, MCQState  # noqa: E402
    except Exception as e:
        st.error(f"Could not import mcq_generator: {e}")
        st.stop()

    initial: MCQState = {
        "topic": topic, "difficulty": difficulty, "count": count,
        "chunks": [], "mcqs_raw": "", "mcqs": [], "attempts": 0, "errors": [],
    }
    with st.spinner(f"Generating {count} {difficulty} MCQ(s)…"):
        result = graph.invoke(initial)

    if not result["mcqs"]:
        st.error("Generation failed after retries.")
        for e in result["errors"]:
            st.markdown(f"- {e}")
    else:
        st.success(f"Generated {len(result['mcqs'])} MCQ(s) in {result['attempts']} attempt(s).")
        for i, mcq in enumerate(result["mcqs"], 1):
            with st.container(border=True):
                st.markdown(f"### Q{i}. {mcq['question']}")
                cols = st.columns(2)
                for j, opt in enumerate(mcq["options"]):
                    is_correct = j == mcq["answer_index"]
                    label = chr(65 + j) + ") " + opt
                    if is_correct:
                        cols[j % 2].success(f"✓ {label}")
                    else:
                        cols[j % 2].markdown(f"○ {label}")
                st.caption(f"**Explanation:** {mcq['explanation']}")
                st.caption(f"**Objective:** {mcq['learning_objective']} · "
                           f"**Difficulty:** {mcq['difficulty']}")

        # Also offer raw JSON
        with st.expander("Raw JSON", expanded=False):
            st.code(json.dumps(result["mcqs"], indent=2), language="json")

# ----- GRAPH & SOURCE -----
st.markdown("---")
show_graph("""
graph TD
    START --> retrieve
    retrieve --> draft
    draft --> validate
    validate -->|retry up to 3| draft
    validate -->|done| END
""")

show_source(OPT_DIR / "mcq_generator.py", label="Show mcq_generator.py")
show_source(OPT_DIR / "eval_mcq.py", label="Show eval suite")
show_source(OPT_DIR / "README.md", language="markdown", label="Show README")

footer("Adapt: drop your `.txt` files into `data/`, delete `chroma_db/`, and re-run.")
