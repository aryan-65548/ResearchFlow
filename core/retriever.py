from core.embedder import Embedder
from core.vector_store import VectorStore


class Retriever:
    """Finds the stored chunks most relevant to a query."""

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        collection_name: str,
        n_results: int = 5
    ):
        self.embedder = embedder
        self.vector_store = vector_store
        self.collection_name = collection_name
        self.n_results = n_results

    def retrieve(self, query: str) -> tuple[list[dict], float]:
        """Returns the matching chunks and their average similarity."""
        if not query.strip():
            raise ValueError("Query cannot be empty")

        chunks = self.vector_store.search(
            collection_name=self.collection_name,
            query_embedding=self.embedder.embed_single(query),
            n_results=self.n_results
        )
        if not chunks:
            return [], 0.0

        avg_score = sum(c["similarity"] for c in chunks) / len(chunks)
        return chunks, round(avg_score, 4)

    @staticmethod
    def format_context(chunks: list[dict]) -> str:
        """Formats chunks for an LLM prompt."""
        return "\n\n---\n\n".join(
            f"[CONTEXT {i} | Source: {c['metadata'].get('source', 'unknown')} | Relevance: {c['similarity']}]\n{c['text']}"
            for i, c in enumerate(chunks, 1)
        )
