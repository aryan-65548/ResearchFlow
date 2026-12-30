from sentence_transformers import SentenceTransformer


class Embedder:
    """Turns text into vectors with a local sentence-transformers model."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            raise ValueError("No texts provided to embed")
        return self.model.encode(texts).tolist()

    def embed_single(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]
