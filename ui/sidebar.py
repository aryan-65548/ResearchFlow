import streamlit as st
from core.translator import Translator
from ui.pipeline import get_chunk_count


def render_sidebar() -> dict:
    with st.sidebar:
        st.title("Settings")
        st.divider()

        st.subheader("Model")
        model = st.selectbox("Groq Model", options=["openai/gpt-oss-120b", "openai/gpt-oss-20b"])

        st.subheader("Translation Language")
        language = st.selectbox("Target Language", options=Translator.SUPPORTED_LANGUAGES)

        st.subheader("RAG Settings")
        n_results = st.slider(
            "Chunks to retrieve",
            min_value=2,
            max_value=10,
            value=5,
            help="More chunks = more context but slower response"
        )
        chunk_size = st.slider(
            "Chunk size",
            min_value=200,
            max_value=1000,
            value=500,
            step=50,
            help="Characters per chunk when processing PDF"
        )

        st.divider()

        st.subheader("Loaded Papers")
        for paper in st.session_state.processed_papers:
            st.success(paper)
        if not st.session_state.processed_papers:
            st.info("No papers loaded yet")

        st.divider()

        st.subheader("Stats")
        st.metric("Papers Loaded", len(st.session_state.processed_papers))
        st.metric("Messages Exchanged", len(st.session_state.chat_history))
        st.metric("Chunks in DB", get_chunk_count())

    return {
        "model": model,
        "language": language,
        "n_results": n_results,
        "chunk_size": chunk_size
    }
