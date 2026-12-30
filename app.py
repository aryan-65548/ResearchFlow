import streamlit as st
from ui.sidebar import render_sidebar
from ui.upload import render_upload_page
from ui.chat import render_chat_page
from ui.translate import render_translate_page

st.set_page_config(
    page_title="ResearchFlow",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.session_state.setdefault("processed_papers", [])
st.session_state.setdefault("papers_metadata", {})
st.session_state.setdefault("papers_text", {})
st.session_state.setdefault("chat_history", [])

st.title("ResearchFlow")
st.caption("Embeddings run locally. Questions, paper excerpts and text to translate are sent to Groq.")

if not st.session_state.processed_papers:
    st.info("""
    Here's how to get started:
    1. Pick a model and language in the **sidebar**
    2. Upload a research paper PDF in the **Upload tab**
    3. Ask questions in the **Chat tab**
    4. Translate sections in the **Translate tab**
    """)

settings = render_sidebar()

tab1, tab2, tab3 = st.tabs(["Upload", "Chat", "Translate"])

with tab1:
    render_upload_page(settings)

with tab2:
    render_chat_page(settings)

with tab3:
    render_translate_page(settings)
