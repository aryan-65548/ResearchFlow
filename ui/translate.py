import streamlit as st
from ui.pipeline import get_translator, render_context


def _render_result(heading: str, original: str, output: str, file_name: str):
    st.subheader(heading)
    st.text_area(heading, value=output, height=200, label_visibility="collapsed")
    st.download_button(
        label="Download",
        data=f"ORIGINAL:\n{original}\n\n{heading.upper()}:\n{output}",
        file_name=file_name,
        mime="text/plain",
        use_container_width=True
    )
    with st.expander("Side by Side Comparison"):
        c1, c2 = st.columns(2)
        with c1:
            st.caption("**Original**")
            st.write(original)
        with c2:
            st.caption(f"**{heading}**")
            st.write(output)


def render_translate_page(settings: dict):
    st.header("Translate Research Paper Text")

    if not st.session_state.processed_papers:
        st.warning("No paper loaded yet. Please upload a paper first in the Upload tab.")
        return

    st.write("Paste any text from the paper below to translate or simplify it.")
    st.divider()

    language = settings["language"]
    col1, col2 = st.columns([3, 1])

    with col1:
        input_text = st.text_area(
            "Text to translate",
            height=200,
            placeholder="Paste any section from the research paper here..."
        )

    with col2:
        st.write("**Options**")
        st.info(f"Target:\n**{language}**")
        st.caption("Change language in sidebar")
        use_context = st.toggle(
            "Use RAG context",
            value=True,
            help="Uses retrieved paper chunks to improve technical term translation"
        )
        if input_text:
            st.caption(f"{len(input_text)} characters")

    st.divider()

    col_translate, col_simplify = st.columns(2)

    with col_translate:
        translate_btn = st.button(
            f"Translate to {language}",
            type="primary",
            use_container_width=True,
            disabled=not input_text.strip()
        )

    with col_simplify:
        simplify_btn = st.button(
            "Simplify to Plain English",
            use_container_width=True,
            disabled=not input_text.strip()
        )

    if not (translate_btn or simplify_btn):
        return

    st.divider()
    try:
        with st.spinner("Working..."):
            translator = get_translator(settings)
            if translate_btn:
                result = translator.translate(input_text, language, use_context)
            else:
                simplified = translator.simplify(input_text)

        if translate_btn:
            _render_result(
                f"{language} Translation", input_text, result["translation"],
                f"translation_{language.lower()}.txt"
            )
            if result["context_used"]:
                render_context(result["context_used"], "Context used for translation")
        else:
            _render_result("Plain English Version", input_text, simplified, "simplified.txt")

    except Exception as e:
        st.error(f"{'Translation' if translate_btn else 'Simplification'} failed: {e}")
        st.info("Check your GROQ_API_KEY in the .env file and your internet connection.")
