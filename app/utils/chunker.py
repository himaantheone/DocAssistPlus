"""
app/utils/chunker.py
Splits raw text into overlapping chunks for embedding.
"""
from langchain.text_splitter import RecursiveCharacterTextSplitter
from app.core.config import get_settings


def chunk_text(text: str, chunk_size: int | None = None, chunk_overlap: int | None = None) -> list[str]:
    """
    Split text into overlapping chunks.
    """
    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=chunk_overlap or settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_text(text)
    # Filter empty chunks
    return [c.strip() for c in chunks if c.strip()]
