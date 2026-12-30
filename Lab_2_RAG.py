"""Lab 2 — RAG over course material with grounded answers and citations."""

import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
BASE = HERE
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "lab2_rag"))

from utils import page_header, show_source, env_warning, footer

load_dotenv()

st.set_page_config(page_title="Lab 2 · RAG", page_icon="📚", layout="wide")

page_header(
    "DAY 1B · HANDS-ON 2",
    "Lab 2 · RAG over Course Material",
    "Index your own .txt files, retrieve relevant chunks, generate grounded answers with citations.",
)
env_warning()

# ----- DATA STATUS -----
DATA_DIR = BASE / "lab2_rag" / "data"
DB_DIR = BASE / "lab2_rag" / "chroma_db"

c1, c2, c3 = st.columns(3)
with c1:
    txts = list(DATA_DIR.glob("*.txt"))
    st.metric("Files in data/", len(txts))
with c2:
    st.metric("Index built?", "Yes" if DB_DIR.exists() else "No")
with c3:
    chars = sum(p.stat().st_size for p in txts)
    st.metric("Total chars", f"{chars:,}" if chars else "0")

# ----- INGESTION -----
st.subheader("1. Build / refresh the index")
st.caption("First run downloads MiniLM (~80 MB). Re-run after changing files in `data/`.")

col_ing, col_upl = st.columns([1, 2])
with col_ing:
    if st.button("Build index from `data/`"):
        try:
            from lab2_rag.build_rag import build_index  # noqa: E402
        except ImportError:
            # Fallback: inline build using the same patterns
            st.warning("build_rag.py doesn't expose build_index() — running its main block")
            import lab2_rag.build_rag as _br  # noqa: E402
        with st.spinner("Indexing… first run downloads the embedding model"):
            try:
                # Re-run the lab's main build code
                import subprocess
                result = subprocess.run(
                    [sys.executable, str(BASE / "lab2_rag" / "build_rag.py")],
                    capture_output=True, text=True, timeout=120, cwd=str(BASE / "lab2_rag"),
                )
                if result.returncode == 0:
                    st.success("Index built. Refresh the page to see updated stats.")
                    st.code(result.stdout[-1000:] or "(no output)")
                else:
                    st.error(f"Build failed:\n{result.stderr[-1000:]}")
            except subprocess.TimeoutExpired:
                st.error("Index build timed out after 120s.")

with col_upl:
    upl = st.file_uploader(
        "Or drop your own .txt file into the corpus",
        type=["txt"], accept_multiple_files=True,
    )
    if upl and st.button("Add uploaded files"):
        DATA_DIR.mkdir(exist_ok=True)
        for f in upl:
            (DATA_DIR / f.name).write_bytes(f.read())
        st.success(f"Added {len(upl)} file(s) to data/. Click 'Build index' to re-index.")

# ----- QUERY -----
st.markdown("---")
st.subheader("2. Query the indexed corpus")

if not DB_DIR.exists():
    st.info("Build the index first (above) before querying.")
else:
    question = st.text_input(
        "Question",
        value="How does TCP congestion control handle packet loss?",
        key="rag_question",
    )
    col_run, col_opt = st.columns([1, 2])
    with col_run:
        k = st.slider("Top-K chunks", 1, 8, 4)
    with col_opt:
        search_type = st.radio("Search mode",
                               ["similarity", "mmr"],
                               horizontal=True,
                               help="MMR adds diversity to results")

    if st.button("Run query", type="primary"):
        try:
            from lab2_rag.query_rag import answer_question
        except ImportError:
            st.error("query_rag.py needs an answer_question() function. "
                     "Run via subprocess fallback.")
            answer_question = None

        if answer_question:
            with st.spinner("Retrieving and answering…"):
                result = answer_question(question, k=k, search_type=search_type)
            st.markdown("### Answer")
            st.markdown(result.get("answer", "(empty)"))
            if result.get("sources"):
                st.caption("Sources: " + ", ".join(result["sources"]))
            with st.expander("Retrieved chunks", expanded=False):
                for i, chunk in enumerate(result.get("chunks", []), 1):
                    st.markdown(f"**Chunk {i}** — `{chunk.get('source', '?')}`")
                    st.markdown(f"> {chunk.get('content', '')[:500]}...")
                    st.markdown("---")
        else:
            # Fallback: run query_rag.py as subprocess
            import subprocess
            with st.spinner("Running query_rag.py as subprocess…"):
                result = subprocess.run(
                    [sys.executable, str(BASE / "lab2_rag" / "query_rag.py"), question],
                    capture_output=True, text=True, timeout=180,
                    cwd=str(BASE / "lab2_rag"),
                )
                st.markdown("### Output")
                st.code(result.stdout or "(no output)")
                if result.returncode != 0:
                    st.error(result.stderr[-1000:])

# ----- SOURCE & NOTES -----
st.markdown("---")
show_source(BASE / "lab2_rag" / "build_rag.py", label="Show build_rag.py")
show_source(BASE / "lab2_rag" / "query_rag.py", label="Show query_rag.py")

with st.expander("📚 Teaching notes for this lab", expanded=False):
    st.markdown("""
**What this teaches:**
- Document loading + chunking with `RecursiveCharacterTextSplitter`
- Local embeddings with `sentence-transformers/all-MiniLM-L6-v2`
- ChromaDB as a persistent vector store
- The grounding system prompt (Day 1B · slide 50)

**Try modifying:**
- Change `chunk_size` in `build_rag.py` from 800 to 300, re-index, compare
- Ask a question NOT in the corpus and verify the bot refuses
- Switch to MMR retrieval — see if diversity helps
- Stretch: add BM25 hybrid retrieval (Day 1B · slide 44)

**Common issues:**
- First run is slow (~30s) due to embedding model download
- ChromaDB errors after parameter changes → delete `chroma_db/` and re-index
- Indian-language content retrieves poorly → MiniLM is English-trained; try `bge-m3`
""")

footer("Next: Lab 3 evaluates whether the RAG bot is actually correct.")
