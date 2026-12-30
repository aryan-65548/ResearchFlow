import os
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from core.retriever import Retriever
from dotenv import load_dotenv

load_dotenv()


class Translator:
    """Answers questions about papers, and translates and simplifies text, with a Groq LLM."""

    SUPPORTED_LANGUAGES = [
        "Hindi", "Gujarati", "Spanish", "French", "German",
        "Chinese", "Japanese", "Arabic", "Portuguese", "Italian",
        "Korean", "Russian", "Dutch", "Turkish", "Bengali"
    ]

    def __init__(self, retriever: Retriever, model_name: str):
        self.retriever = retriever

        api_key = os.getenv("GROQ_API_KEY")

        # Fallback for Streamlit Community Cloud secrets (st.secrets)
        if not api_key:
            try:
                import streamlit as st
                api_key = st.secrets.get("GROQ_API_KEY")
            except Exception:
                pass

        if not api_key:
            raise ValueError(
                "GROQ_API_KEY not found. Set it in your .env file, environment "
                "variables, or Streamlit secrets."
            )

        self.llm = ChatGroq(
            model=model_name,
            api_key=api_key,
            temperature=0.3
        )

    def answer_question(self, question: str) -> dict:
        """Returns a dict with answer, context_used and avg_relevance."""
        chunks, avg_relevance = self.retriever.retrieve(question)

        if avg_relevance < 0.25:
            return {
                "answer": "I couldn't find relevant information in the paper to answer this question.",
                "context_used": [],
                "avg_relevance": avg_relevance
            }

        context = self.retriever.format_context(chunks)

        system_message = SystemMessage(content="""You are an expert research paper assistant.
Your job is to answer questions about research papers clearly and accurately.

Rules:
- Only use the provided context to answer
- If the context doesn't contain the answer, say so honestly
- Use simple language to explain complex concepts
- Be concise but complete
- Always cite which context section your answer comes from""")

        human_message = HumanMessage(content=f"""Here is the relevant context from the research paper:

{context}

Based on the context above, please answer this question:
{question}""")

        response = self.llm.invoke([system_message, human_message])

        return {
            "answer": response.content,
            "context_used": chunks,
            "avg_relevance": avg_relevance
        }

    def translate(
        self,
        text: str,
        target_language: str,
        use_context: bool = True
    ) -> dict:
        """
        Returns a dict with translation and context_used.
        use_context adds related paper chunks to the prompt as a terminology reference.
        """
        context = ""
        chunks = []
        if use_context:
            chunks, _ = self.retriever.retrieve(text[:200])
            chunks = chunks[:2]
            context = "\n\n".join(
                f"[Reference {i}]: {c['text']}" for i, c in enumerate(chunks, 1)
            )

        system_message = SystemMessage(content=f"""You are an expert scientific translator
specializing in translating research papers into {target_language}.

Rules:
- Translate accurately and naturally into {target_language}
- Preserve all technical terms correctly
- Keep the academic tone of the original
- Do not add explanations — only translate
- If a technical term has no translation, keep it in English""")

        if context:
            human_content = f"""Use this reference context for correct technical terminology:

{context}

Now translate the following text into {target_language}:

{text}

Provide ONLY the translation, nothing else."""
        else:
            human_content = f"""Translate the following research paper text into {target_language}:

{text}

Provide ONLY the translation, nothing else."""

        human_message = HumanMessage(content=human_content)

        response = self.llm.invoke([system_message, human_message])

        return {
            "translation": response.content,
            "context_used": chunks
        }

    def simplify(self, text: str) -> str:
        system_message = SystemMessage(content="""You are an expert at explaining
complex research concepts in simple, everyday language.

Rules:
- Explain as if talking to a smart 16 year old
- Replace jargon with simple words
- Use analogies where helpful
- Keep it concise""")

        human_message = HumanMessage(content=f"""Simplify this research paper text
into plain English:

{text}""")

        return self.llm.invoke([system_message, human_message]).content
