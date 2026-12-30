"""Capstone Option B — Doubt-Clearing Bot."""

import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
BASE = HERE
OPT_DIR = BASE / "capstone_references" / "option_b_doubt_bot"
sys.path.insert(0, str(OPT_DIR))

from utils import page_header, show_source, show_graph, env_warning, footer

load_dotenv()

st.set_page_config(page_title="Option B · Doubt Bot", page_icon="💬", layout="wide")

page_header(
    "CAPSTONE · OPTION B",
    "Option B · Doubt-Clearing Bot",
    "Grounded chatbot with hybrid retrieval (BM25 + vector), chunk grading, and a strict refusal path.",
)
env_warning()

# Initialize chat history in session state
if "doubt_messages" not in st.session_state:
    st.session_state.doubt_messages = []

# ----- SIDEBAR CONTROLS -----
with st.sidebar:
    st.markdown("### Suggested questions")
    sample_qs = [
        "What is TCP slow start and how does cwnd grow?",
        "How does TCP BBR differ from TCP Cubic?",
        "Why is merge sort considered stable?",
        "What is the load factor in a hash table?",
        "Who won the Champions League last year?  ← out-of-corpus",
        "explain it  ← deliberately vague",
    ]
    for q in sample_qs:
        if st.button(q, key=f"sample_{hash(q)}", use_container_width=True):
            st.session_state.doubt_pending = q

    st.markdown("---")
    if st.button("🗑 Clear chat", use_container_width=True):
        st.session_state.doubt_messages = []
        st.rerun()

# ----- CHAT HISTORY -----
st.subheader("Chat")
for msg in st.session_state.doubt_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption("Sources: " + ", ".join(msg["sources"]))

# ----- INPUT -----
user_q = st.chat_input("Ask about TCP, sorting, or hash tables…")
pending = st.session_state.pop("doubt_pending", None)
question = user_q or pending

if question:
    st.session_state.doubt_messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    try:
        from doubt_bot import ask  # noqa: E402
    except Exception as e:
        st.error(f"Could not import doubt_bot: {e}")
        st.stop()

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            out = ask(question)
        st.markdown(out["answer"])
        if out.get("citations"):
            st.caption("Sources: " + ", ".join(out["citations"]))

    st.session_state.doubt_messages.append({
        "role": "assistant",
        "content": out["answer"],
        "sources": out.get("citations", []),
    })

# ----- GRAPH & SOURCE -----
st.markdown("---")
show_graph("""
graph TD
    START --> classify
    classify -->|in_scope| retrieve
    classify -->|out_of_scope| refuse
    classify -->|clarify| clarify
    retrieve --> grade
    grade --> answer
    answer --> END
    refuse --> END
    clarify --> END
""")

show_source(OPT_DIR / "doubt_bot.py", label="Show doubt_bot.py")
show_source(OPT_DIR / "eval_doubt_bot.py", label="Show eval suite")
show_source(OPT_DIR / "README.md", language="markdown", label="Show README")

with st.expander("📚 Adapt for your subject", expanded=False):
    st.markdown(f"""
1. Replace `.txt` files in `{OPT_DIR / 'data'}` with your course material
2. Delete `{OPT_DIR / 'chroma_db'}` so the index rebuilds
3. Edit the `CLASSIFY_SYSTEM` prompt in `doubt_bot.py` to list your corpus topics
4. Edit `EVAL_CASES` in `eval_doubt_bot.py` with questions students actually ask
5. Run `python eval_doubt_bot.py` to verify quality before showing to students
""")

footer("Option B is the most-forked capstone — best fit for any subject with stable reference material.")
