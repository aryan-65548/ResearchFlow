import re

import fitz  # PyMuPDF


class PDFLoader:
    """Extracts clean text from a PDF, given as a path or as bytes."""

    def __init__(self, source: str | bytes, max_pages: int | None = None):
        opened = fitz.open(stream=source, filetype="pdf") if isinstance(source, bytes) else fitz.open(source)
        with opened as document:
            if document.needs_pass:
                raise ValueError("This PDF is password protected")
            self.page_count = len(document)
            if max_pages and self.page_count > max_pages:
                raise ValueError(f"This PDF has {self.page_count} pages. The limit is {max_pages}.")
            cleaned = ((number, self._clean(page.get_text("text"))) for number, page in enumerate(document, 1))
            self.pages = [(number, text) for number, text in cleaned if text]

        if not self.pages:
            raise ValueError("No text found in this PDF. It may contain only scanned images.")
        self.text = "\n".join(text for _, text in self.pages)

    @staticmethod
    def _clean(text: str) -> str:
        text = re.sub(r'\n{3,}', '\n\n', text)
        # Rejoin words hyphenated across lines ("meth-\nod")
        text = re.sub(r'-\n', '', text)
        # Rejoin lines that continue the same sentence
        text = re.sub(r'(?<![.!?])\n(?=[a-z])', ' ', text)
        # Drop lone surrogates, which cannot be encoded, and NUL, which Postgres rejects
        text = text.encode('utf-8', errors='ignore').decode('utf-8').replace('\x00', '')
        return text.strip()
