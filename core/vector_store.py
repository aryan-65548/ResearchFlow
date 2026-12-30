import os

import chromadb
from chromadb.errors import NotFoundError


class VectorStore:
    """Stores and searches chunk embeddings in a ChromaDB database on disk."""

    def __init__(self, persist_path: str = "./data/chroma_db"):
        os.makedirs(persist_path, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_path)

    def _collection(self, collection_name: str):
        return self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add_chunks(self, collection_name: str, chunks: list[dict], embeddings: list[list[float]]):
        """chunks and embeddings must be in the same order."""
        self._collection(collection_name).add(
            ids=[c["id"] for c in chunks],
            embeddings=embeddings,
            documents=[c["text"] for c in chunks],
            metadatas=[c["metadata"] for c in chunks]
        )

    def search(self, collection_name: str, query_embedding: list[float], n_results: int = 5) -> list[dict]:
        """Returns the closest chunks, each with text, metadata and similarity."""
        results = self._collection(collection_name).query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"]
        )
        return [
            {"text": text, "metadata": metadata, "similarity": round(1 - distance, 4)}
            for text, metadata, distance in zip(
                results["documents"][0], results["metadatas"][0], results["distances"][0]
            )
        ]

    def get_collection_count(self, collection_name: str) -> int:
        return self._collection(collection_name).count()

    def delete_collection(self, collection_name: str):
        try:
            self.client.delete_collection(collection_name)
        except NotFoundError:
            pass
