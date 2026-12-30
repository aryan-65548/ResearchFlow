import re

import fitz  # PyMuPDF


class PDFLoader:
    """Extracts clean text from a PDF."""

    def __init__(self, file_path: str):
        with fitz.open(file_path) as document:
            self.page_count = len(document)
            pages = [page.get_text("text") for page in document]
        self.text = self._clean("\n".join(p for p in pages if p.strip()))

    @staticmethod
    def _clean(text: str) -> str:
        if not text:
            raise ValueError("No text found in this PDF. It may contain only scanned images.")

        text = re.sub(r'\n{3,}', '\n\n', text)
        # Rejoin words hyphenated across lines ("meth-\nod")
        text = re.sub(r'-\n', '', text)
        # Rejoin lines that continue the same sentence
        text = re.sub(r'(?<![.!?])\n(?=[a-z])', ' ', text)
        # Drop lone surrogates, which cannot be encoded
        text = text.encode('utf-8', errors='ignore').decode('utf-8')
        return text.strip()
