from typing import List
from PyPDF2 import PdfReader

def load_pdf_text(path: str) -> List[str]:
    """Load PDF and return list of page texts."""
    reader = PdfReader(path)
    pages = []
    for p in reader.pages:
        text = p.extract_text() or ""
        pages.append(text)
    return pages

def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200):
    """Split a long text into overlapping chunks."""
    chunks = []
    start = 0
    length = len(text)
    if length <= chunk_size:
        return [text]
    while start < length:
        end = min(start + chunk_size, length)
        chunk = text[start:end]
        chunks.append(chunk)
        if end == length:
            break
        start = max(0, end - overlap)
    return chunks
