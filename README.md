# ResearchFlow

**Translate, understand, and discover research papers — powered by Groq.**

ResearchFlow is a research assistant built with RAG (Retrieval Augmented Generation). Upload any research paper, ask questions about it, translate sections into 15 languages, and discover related papers from arXiv — using Groq's fast cloud LLM inference.

---

## Features

- **PDF Upload & Processing** — extract, chunk, and embed any research paper
- **RAG-powered Q&A** — ask questions and get answers grounded in the paper
- **Translation** — translate any section into 15 languages with technical term accuracy
- **Simplify** — convert complex academic text into plain English
- **arXiv Search** — search and import papers directly from arXiv
- **Paper Recommender** — get recommendations based on your uploaded papers
- **Fast cloud inference** — powered by Groq's LPU-based API, no local GPU needed

---

## Tech Stack

| Layer | Tool |
|---|---|
| Frontend | Streamlit |
| RAG Orchestration | LangChain |
| LLM | Groq API (openai/gpt-oss-120b / openai/gpt-oss-20b) |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector Store | ChromaDB |
| PDF Parsing | PyMuPDF |
| Paper Discovery | arXiv API |

---

## Getting Started

### Prerequisites

- Python 3.11+
- A free [Groq API key](https://console.groq.com/keys)

### Installation

```bash
# Clone the repo
git clone https://github.com/aryan-65548/ResearchFlow.git
cd ResearchFlow

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Add your Groq API key
echo 'GROQ_API_KEY=your_groq_api_key_here' > .env
```

### Run

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Backend (in progress)

A FastAPI service is replacing the Streamlit app. It has accounts, private papers and background PDF processing. Search and chat are still only in the Streamlit app.

You need Docker for Postgres. Run each command from the repo root, with the API and the worker in separate terminals:

```bash
docker compose up -d --wait                 # Postgres with pgvector on port 5440
python -m uvicorn backend.main:app --reload # API docs at http://localhost:8000/docs
python -m backend.worker                    # Processes uploaded PDFs
```

The API and the worker both apply database migrations when they start. Set `DATABASE_URL` to use another database. Safari rejects the login cookie on `http://localhost` unless you set `COOKIE_SECURE=0`.

Run the tests against a separate database, because they wipe it:

```bash
pip install -r requirements-dev.txt
docker compose exec db createdb -U researchflow researchflow_test
TEST_DATABASE_URL=postgresql://researchflow:researchflow@localhost:5440/researchflow_test python -m pytest backend
```

---

## Deployment (Streamlit Community Cloud)

1. Push this repo to GitHub (make sure `.env` is **not** committed — it's in `.gitignore`).
2. Go to [share.streamlit.io](https://share.streamlit.io) and create a new app, pointing it at `app.py`.
3. In the app's **Settings → Secrets**, add:
   ```toml
   GROQ_API_KEY = "your_groq_api_key_here"
   ```
4. Deploy. Since the LLM now runs via the Groq API, no GPU or local model server is needed — the free Streamlit Cloud tier is enough.

The same `GROQ_API_KEY` env var works for any other host (Render, Railway, Hugging Face Spaces, Docker, etc.) — just set it as an environment variable / secret on that platform.

---

## Usage

1. **Upload** a research paper PDF in the Upload tab
2. **Chat** — ask any question about the paper in the Chat tab
3. **Translate** — paste any section and translate or simplify it
4. **Discover** — search arXiv or get recommendations based on your paper

---

## Project Structure

```
ResearchFlow/
├── app.py                  # Streamlit entry point
├── requirements.txt
├── core/
│   ├── pdf_loader.py       # PDF text extraction
│   ├── chunker.py          # Text splitting
│   ├── embedder.py         # Vector embeddings
│   ├── vector_store.py     # ChromaDB storage
│   ├── retriever.py        # Similarity search
│   ├── translator.py       # LLM translation + QA
│   └── arxiv_client.py     # arXiv search + recommender
├── ui/
│   ├── pipeline.py         # Shared PDF ingestion and session objects
│   ├── sidebar.py
│   ├── upload.py
│   ├── chat.py
│   ├── translate.py
│   └── discover.py
└── data/
    ├── uploads/
    └── chroma_db/
```

---

## Supported Languages

Hindi, Gujarati, Spanish, French, German, Chinese, Japanese, Arabic, Portuguese, Italian, Korean, Russian, Dutch, Turkish, Bengali

---

## License

MIT
