"""Shared utilities for FDP Streamlit pages."""

from pathlib import Path
import streamlit as st

NAVY = "#1E2761"
ACCENT = "#F2A65A"
ICE = "#EFF4FB"

CARD_CSS = f"""
<style>
  .stApp {{ background: white; }}
  h1, h2, h3 {{ color: {NAVY}; font-family: 'Cambria', Georgia, serif; }}
  .kicker {{
    color: {ACCENT}; font-weight: 700; font-size: 0.85rem;
    letter-spacing: 0.15em; text-transform: uppercase;
  }}
  .footer-note {{
    color: #6B7280; font-style: italic; font-size: 0.85rem; margin-top: 1rem;
  }}
  div.stCodeBlock {{ font-size: 0.85rem; }}
</style>
"""


def page_header(kicker: str, title: str, subtitle: str = None):
    """Standard page header — call once at the top of each page."""
    st.markdown(CARD_CSS, unsafe_allow_html=True)
    st.markdown(f'<p class="kicker">{kicker}</p>', unsafe_allow_html=True)
    st.title(title)
    if subtitle:
        st.markdown(f"*{subtitle}*")


def show_source(path: Path, language: str = "python", label: str = "Show source"):
    """Expandable source-viewer at the bottom of a page."""
    if not path.exists():
        st.warning(f"Source not found at {path}")
        return
    with st.expander(f"📄 {label}: `{path.name}`", expanded=False):
        st.code(path.read_text(encoding="utf-8"), language=language)


def show_graph(mermaid: str, label: str = "Show graph topology"):
    """Render a LangGraph topology as Mermaid in an expander."""
    with st.expander(f"📊 {label}", expanded=False):
        st.markdown(f"```mermaid\n{mermaid}\n```")
        # Also render via st.graphviz if user prefers — Mermaid via markdown works in modern Streamlit


def env_warning():
    """Show a warning if GROQ_API_KEY is missing — call near top of every page."""
    import os
    if not os.environ.get("GROQ_API_KEY"):
        st.error(
            "⚠ **GROQ_API_KEY not set.** Get a free key at "
            "[console.groq.com](https://console.groq.com) "
            "and put it in a `.env` file at the project root, or "
            "set `GROQ_API_KEY=...` in your shell before running Streamlit."
        )
        st.stop()


def footer(text: str = None):
    """Small italicized footer at the bottom of a page."""
    if text is None:
        text = "Materials are yours to keep, adapt, and re-teach. Do good with them."
    st.markdown(f'<p class="footer-note">{text}</p>', unsafe_allow_html=True)
