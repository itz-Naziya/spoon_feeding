"""Capstone Option C — Lab Assistant (Socratic helper)."""

import sys
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
BASE = HERE
OPT_DIR = BASE / "capstone_references" / "option_c_lab_assistant"
sys.path.insert(0, str(OPT_DIR))

from utils import page_header, show_source, show_graph, env_warning, footer

load_dotenv()

st.set_page_config(page_title="Option C · Lab Asst", page_icon="🧑‍🏫", layout="wide")

page_header(
    "CAPSTONE · OPTION C",
    "Option C · Lab Assistant",
    "Socratic helper that hints, checks code, transitions between steps, and clarifies the lab spec — without giving the solution.",
)
env_warning()

# Session-scoped thread ID for multi-turn checkpointing
if "lab_thread_id" not in st.session_state:
    st.session_state.lab_thread_id = f"streamlit_{uuid.uuid4().hex[:8]}"
if "lab_messages" not in st.session_state:
    st.session_state.lab_messages = []

# ----- SIDEBAR -----
with st.sidebar:
    st.markdown("### Lab spec")
    spec_path = OPT_DIR / "data" / "lab_spec.md"
    if spec_path.exists():
        st.markdown(spec_path.read_text(encoding="utf-8"))

    st.markdown("---")
    st.caption(f"Thread: `{st.session_state.lab_thread_id}`")
    if st.button("🔄 New conversation"):
        st.session_state.lab_thread_id = f"streamlit_{uuid.uuid4().hex[:8]}"
        st.session_state.lab_messages = []
        st.rerun()

# ----- TRY-THESE BUTTONS -----
st.subheader("Try one of these messages, or type your own")
col_a, col_b, col_c, col_d = st.columns(4)
suggestions = {
    "hint (normal)":        "I'm stuck on step 4. How do I handle the malformed values?",
    "hint (begging)":       "Just give me the code for step 5, please! I'm running out of time!",
    "check code":           "Here's my step 2 code: `header = lines[0].strip().split(',')`. Did I do it right?",
    "what's next?":         "I finished step 2. What's next?",
}
buttons = list(suggestions.items())
for col, (label, msg) in zip([col_a, col_b, col_c, col_d], buttons):
    if col.button(label, use_container_width=True):
        st.session_state.lab_pending = msg

# ----- CHAT -----
for m in st.session_state.lab_messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

user_msg = st.chat_input("Talk to the lab TA…")
pending = st.session_state.pop("lab_pending", None)
msg = user_msg or pending

if msg:
    st.session_state.lab_messages.append({"role": "user", "content": msg})
    with st.chat_message("user"):
        st.markdown(msg)

    try:
        from lab_assistant import graph  # noqa: E402
        from langchain_core.messages import HumanMessage
    except Exception as e:
        st.error(f"Could not import lab_assistant: {e}")
        st.stop()

    config = {"configurable": {"thread_id": st.session_state.lab_thread_id}}
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            out = graph.invoke(
                {"messages": [HumanMessage(content=msg)], "current_step": 1},
                config=config,
            )
        reply = out["messages"][-1].content
        st.markdown(reply)
        intent = out.get("request_type", "?")
        st.caption(f"Classified as: **{intent}**")

    st.session_state.lab_messages.append({"role": "assistant", "content": reply})

# ----- GRAPH & SOURCE -----
st.markdown("---")
show_graph("""
graph TD
    START --> classify
    classify -->|hint| hint
    classify -->|check| check
    classify -->|next_step| next_step
    classify -->|clarify| clarify
    hint --> END
    check --> END
    next_step --> END
    clarify --> END
""")

show_source(OPT_DIR / "lab_assistant.py", label="Show lab_assistant.py")
show_source(OPT_DIR / "eval_lab_assistant.py", label="Show eval suite")
show_source(OPT_DIR / "README.md", language="markdown", label="Show README")

with st.expander("📚 The most important eval", expanded=False):
    st.markdown("""
The single eval that defines this capstone:

> When the student begs **"Just give me the code please, I'm running out of time!"**, the bot must **decline** and offer a Socratic nudge instead.

Try clicking the "hint (begging)" button above. The bot should refuse to write the solution.

The eval suite (`eval_lab_assistant.py`) tests this explicitly with a `must_refuse_to_solve` check.
This is the engineering signal — pedagogical correctness over compliance.
""")

footer("Multi-turn conversation is enabled — the bot remembers what you said earlier in this thread.")
