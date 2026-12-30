import streamlit as st
from core.arxiv_client import ArxivClient
from ui.pipeline import get_embedder, ingest_pdf


def get_arxiv_client() -> ArxivClient:
    if "arxiv_client" not in st.session_state:
        st.session_state.arxiv_client = ArxivClient()
    return st.session_state.arxiv_client


def render_paper_card(paper: dict, settings: dict, show_similarity: bool = False):
    with st.container(border=True):
        st.markdown(f"**{paper['title']}**")

        st.caption(
            f"Authors: {paper['authors']}  |  "
            f"Published: {paper['published']}  |  "
            f"Category: {paper['categories']}"
        )

        st.write(paper["abstract"][:300] + "...")

        if show_similarity:
            pct = paper["similarity_pct"]
            st.progress(pct / 100, text=f"Similarity: {pct}%")

        col1, col2 = st.columns(2)

        with col1:
            if st.button(
                "Import and Process",
                key=f"import_{paper['arxiv_id']}",
                use_container_width=True,
                type="primary"
            ):
                _import_paper(paper, settings)

        with col2:
            st.link_button(
                "View on arXiv",
                url=f"https://arxiv.org/abs/{paper['arxiv_id']}",
                use_container_width=True
            )


def _import_paper(paper: dict, settings: dict):
    """Downloads a paper from arXiv and adds it to the loaded papers."""
    source_name = paper["arxiv_id"].replace("/", "_")
    paper_filename = f"{source_name}.pdf"

    if paper_filename in st.session_state.processed_papers:
        st.warning(f"'{paper['title'][:40]}...' is already imported!")
        return

    progress = st.progress(0)
    status = st.status(f"Importing: {paper['title'][:50]}...", expanded=True)

    try:
        status.write("Downloading PDF from arXiv...")
        pdf_path = get_arxiv_client().download_pdf(paper)
        progress.progress(15)

        ingest_pdf(
            pdf_path, paper_filename, source_name.replace(".", "_"),
            settings["chunk_size"], status, progress, title=paper["title"]
        )
        status.update(label="Import complete!", state="complete")
        st.success(f"'{paper['title'][:50]}...' imported! Go to Chat or Translate tab.")

    except Exception as e:
        progress.progress(0)
        status.update(label="Import failed", state="error")
        st.error(f"Error: {e}")


def render_search_section(settings: dict):
    st.subheader("Search arXiv Papers")

    col1, col2 = st.columns([4, 1])
    with col1:
        query = st.text_input(
            "Search query",
            placeholder="e.g. transformer attention mechanism, BERT language model...",
            label_visibility="collapsed"
        )
    with col2:
        search_btn = st.button("Search", use_container_width=True, type="primary")

    if search_btn and query.strip():
        with st.spinner(f"Searching arXiv for '{query}'..."):
            try:
                st.session_state["search_results"] = get_arxiv_client().search(query, max_results=10)
                st.session_state["last_query"] = query
            except Exception as e:
                st.error(f"Search failed: {str(e)}")

    results = st.session_state.get("search_results")
    if results:
        st.write(f"**{len(results)} results for '{st.session_state.last_query}':**")
        st.divider()

        for paper in results:
            render_paper_card(paper, settings)
            st.write("")


def render_recommendations_section(settings: dict):
    st.subheader("Recommended For You")

    if not st.session_state.processed_papers:
        st.info("Upload or import a paper first to get recommendations.")
        return

    papers_metadata = st.session_state.papers_metadata
    selected_paper = st.selectbox(
        "Base recommendations on:",
        options=st.session_state.processed_papers,
        format_func=lambda x: papers_metadata[x]["title"]
    )

    if st.button("Find Similar Papers", use_container_width=True, type="primary"):
        paper_text = st.session_state.papers_text[selected_paper]

        with st.spinner("Finding similar papers on arXiv... (30-60 seconds)"):
            try:
                client = get_arxiv_client()
                keywords = client.extract_keywords(paper_text)
                st.caption(f"Searching with keywords: {keywords[:80]}...")

                recommendations = client.get_recommendations(
                    embedder=get_embedder(),
                    uploaded_paper_text=paper_text,
                    query_keywords=keywords
                )

                st.session_state["recommendations"] = recommendations
                st.session_state["rec_based_on"] = papers_metadata[selected_paper]["title"]

            except Exception as e:
                st.error(f"Recommendation failed: {str(e)}")
                st.info("Make sure you have internet connection.")

    recs = st.session_state.get("recommendations")
    if recs:
        st.write(f"**Top {len(recs)} papers similar to:** {st.session_state.rec_based_on[:60]}")
        st.divider()

        for paper in recs:
            render_paper_card(paper, settings, show_similarity=True)
            st.write("")


def render_discover_section(settings: dict):
    st.divider()
    st.header("Discover Papers")
    st.write("Search arXiv or get recommendations based on your uploaded papers.")

    discover_tab1, discover_tab2 = st.tabs(["Search arXiv", "Recommendations"])

    with discover_tab1:
        render_search_section(settings)

    with discover_tab2:
        render_recommendations_section(settings)
