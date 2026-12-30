import os
import tempfile

import streamlit as st
from ui.discover import render_discover_section
from ui.pipeline import COLLECTION, get_chunk_count, ingest_pdf


def render_upload_page(settings: dict):
    st.header("Upload Research Paper")

    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

    if uploaded_file is not None:
        col1, col2 = st.columns(2)
        col1.metric("File Name", uploaded_file.name)
        col2.metric("File Size", f"{round(uploaded_file.size / 1024, 2)} KB")

        st.divider()

        if st.button("Process Paper", type="primary", use_container_width=True):
            if uploaded_file.name in st.session_state.processed_papers:
                st.warning(f"'{uploaded_file.name}' is already processed! Upload a different paper or clear the database.")
            else:
                _process_pdf(uploaded_file, settings)

    st.divider()
    st.subheader("Database Management")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Clear All Papers", use_container_width=True):
            try:
                if "vector_store" in st.session_state:
                    st.session_state.vector_store.delete_collection(COLLECTION)
                st.session_state.processed_papers = []
                st.session_state.papers_metadata = {}
                st.session_state.papers_text = {}
                st.session_state.chat_history = []
                st.rerun()
            except Exception as e:
                st.error(f"Error clearing: {e}")

    with col2:
        st.metric("Chunks in database", get_chunk_count())

    render_discover_section(settings)


def _process_pdf(uploaded_file, settings: dict):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())

    source_name = os.path.splitext(uploaded_file.name)[0].replace(" ", "_").lower()
    progress = st.progress(0)
    status = st.status("Processing...", expanded=True)

    try:
        metadata = ingest_pdf(
            tmp_file.name, uploaded_file.name, source_name,
            settings["chunk_size"], status, progress
        )
        status.update(label="Processing complete!", state="complete")
        st.success("Paper processed. Go to the Chat or Translate tab.")

        col1, col2, col3 = st.columns(3)
        col1.metric("Pages", metadata["pages"])
        col2.metric("Chunks Created", metadata["chunks"])
        col3.metric("Characters", f"{metadata['characters']:,}")

    except Exception as e:
        progress.progress(0)
        status.update(label="Processing failed", state="error")
        st.error(f"Error: {e}")
    finally:
        os.unlink(tmp_file.name)
