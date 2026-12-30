from langchain_text_splitters import RecursiveCharacterTextSplitter


class Chunker:
    """Splits extracted PDF text into overlapping chunks."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", "!", "?", " "]
        )

    def split(self, text: str, source_name: str) -> list[dict]:
        """Returns chunks as dicts with id, text and metadata."""
        if not text.strip():
            raise ValueError("Text is empty, nothing to chunk")

        texts = self.splitter.split_text(text)
        return [
            {
                "id": f"{source_name}_chunk_{index}",
                "text": chunk_text,
                "metadata": {
                    "source": source_name,
                    "chunk_index": index,
                    "total_chunks": len(texts),
                    "char_count": len(chunk_text)
                }
            }
            for index, chunk_text in enumerate(texts)
        ]
