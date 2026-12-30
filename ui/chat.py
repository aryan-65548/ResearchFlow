import streamlit as st
from ui.pipeline import get_translator, render_context


def render_chat_page(settings: dict):
    st.header("Ask Questions About The Paper")

    if not st.session_state.processed_papers:
        st.warning("No paper loaded yet. Please upload a paper first in the Upload tab.")
        return

    with st.expander(f"{len(st.session_state.processed_papers)} paper(s) loaded"):
        for paper in st.session_state.processed_papers:
            meta = st.session_state.papers_metadata[paper]
            st.write(f"**{paper}**: {meta['pages']} pages, {meta['chunks']} chunks")

    st.divider()

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if message.get("context"):
                render_context(message["context"], "View retrieved context")

    question = st.chat_input("Ask anything about the paper...")

    if question:
        with st.chat_message("user"):
            st.write(question)
        st.session_state.chat_history.append({"role": "user", "content": question})

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = get_translator(settings).answer_question(question)
                    answer = result["answer"]
                    context = result["context_used"]

                    st.write(answer)
                    if context:
                        st.caption(f"Relevance score: {result['avg_relevance']}")
                        render_context(context, "View retrieved context")
                    else:
                        st.caption("Low relevance. The paper may not cover this topic.")

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "context": context
                    })

                except Exception as e:
                    error_msg = f"Error: {e}\n\nCheck your GROQ_API_KEY in the .env file and your internet connection."
                    st.error(error_msg)
                    st.session_state.chat_history.append({"role": "assistant", "content": error_msg})

    if st.session_state.chat_history:
        st.divider()
        if st.button("Clear Chat History", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
