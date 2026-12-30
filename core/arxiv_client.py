import os

import arxiv
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from core.embedder import Embedder


class ArxivClient:
    """Searches arXiv, downloads PDFs and recommends similar papers."""

    def __init__(self):
        self.client = arxiv.Client()

    def search(self, query: str, max_results: int = 10) -> list[dict]:
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance
        )

        results = []
        for paper in self.client.results(search):
            results.append({
                "title": paper.title,
                "authors": ", ".join(a.name for a in paper.authors[:3]) +
                           (" et al." if len(paper.authors) > 3 else ""),
                "abstract": paper.summary,
                "published": paper.published.strftime("%Y-%m-%d"),
                "arxiv_id": paper.entry_id.split("/")[-1],
                "categories": ", ".join(paper.categories[:2]),
                "paper_obj": paper
            })

        return results

    def download_pdf(self, paper_dict: dict, save_dir: str = "./data/uploads") -> str:
        """Downloads the PDF unless it is already on disk. Returns its path."""
        os.makedirs(save_dir, exist_ok=True)

        filename = f"{paper_dict['arxiv_id'].replace('/', '_')}.pdf"
        save_path = os.path.join(save_dir, filename)

        if not os.path.exists(save_path):
            paper_dict["paper_obj"].download_pdf(dirpath=save_dir, filename=filename)

        return save_path

    def get_recommendations(
        self,
        embedder: Embedder,
        uploaded_paper_text: str,
        query_keywords: str,
        top_n: int = 5,
        candidate_pool: int = 20
    ) -> list[dict]:
        """Searches arXiv for candidates and ranks their abstracts by similarity to the paper."""
        candidates = self.search(query_keywords, max_results=candidate_pool)
        if not candidates:
            return []

        # The first 2000 characters usually cover the abstract and introduction
        paper_embedding = np.array([embedder.embed_single(uploaded_paper_text[:2000])])
        candidate_embeddings = np.array(embedder.embed_texts([c["abstract"] for c in candidates]))
        similarities = cosine_similarity(paper_embedding, candidate_embeddings)[0]

        return [
            {**candidates[idx], "similarity_pct": round(float(similarities[idx]) * 100, 1)}
            for idx in np.argsort(similarities)[::-1][:top_n]
        ]

    def extract_keywords(self, text: str) -> str:
        """Uses the first three non-empty lines, usually the title area, as an arXiv query."""
        lines = [l.strip() for l in text[:500].split("\n") if l.strip()]
        return " ".join(lines[:3])[:150]
