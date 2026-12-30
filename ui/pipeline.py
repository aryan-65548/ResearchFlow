import streamlit as st
from core.chunker import Chunker
from core.embedder import Embedder
from core.pdf_loader import PDFLoader
from core.retriever import Retriever
from core.translator import Translator
from core.vector_store import VectorStore

COLLECTION = "research_papers"


def get_embedder() -> Embedder:
    if "embedder" not in st.session_state:
        st.session_state.embedder = Embedder()
    return st.session_state.embedder


def get_vector_store() -> VectorStore:
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = VectorStore()
    return st.session_state.vector_store


def get_chunk_count() -> int:
    if "vector_store" not in st.session_state:
        return 0
    return st.session_state.vector_store.get_collection_count(COLLECTION)


def get_translator(settings: dict) -> Translator:
    """Builds the translator once per model and keeps it in session state."""
    key = f"pipeline_{settings['model']}"
    if key not in st.session_state:
        with st.spinner("Loading AI pipeline..."):
            retriever = Retriever(
                embedder=get_embedder(),
                vector_store=get_vector_store(),
                collection_name=COLLECTION,
                n_results=settings["n_results"]
            )
            st.session_state[key] = Translator(retriever, settings["model"])
    return st.session_state[key]


def ingest_pdf(
    path: str,
    paper_name: str,
    source_name: str,
    chunk_size: int,
    status,
    progress,
    title: str | None = None
) -> dict:
    """Extracts, chunks, embeds and stores a PDF, then adds it to the loaded papers."""
    status.write("Extracting text...")
    loader = PDFLoader(path)
    status.write(f"Extracted {len(loader.text):,} characters from {loader.page_count} pages")
    progress.progress(30)

    chunks = Chunker(chunk_size=chunk_size).split(loader.text, source_name)
    status.write(f"Created {len(chunks)} chunks")
    progress.progress(50)

    status.write("Generating embeddings...")
    embeddings = get_embedder().embed_texts([c["text"] for c in chunks])
    progress.progress(75)

    status.write("Storing in vector database...")
    get_vector_store().add_chunks(COLLECTION, chunks, embeddings)

    metadata = {
        "title": title or paper_name,
        "pages": loader.page_count,
        "chunks": len(chunks),
        "characters": len(loader.text)
    }
    st.session_state.processed_papers.append(paper_name)
    st.session_state.papers_metadata[paper_name] = metadata
    st.session_state.papers_text[paper_name] = loader.text
    progress.progress(100)
    return metadata


def render_context(chunks: list[dict], label: str):
    with st.expander(label):
        for i, chunk in enumerate(chunks, 1):
            st.caption(f"Chunk {i} | Relevance: {chunk['similarity']}")
            st.text(chunk["text"][:300])
            st.divider()
