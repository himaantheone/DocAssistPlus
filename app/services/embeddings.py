"""
app/services/embeddings.py
Generates embeddings using OpenAI text-embedding-3-small.
"""
from functools import lru_cache
from langchain_openai import OpenAIEmbeddings
from app.core.config import get_settings


@lru_cache
def get_embedding_model() -> OpenAIEmbeddings:
    settings = get_settings()
    return OpenAIEmbeddings(
        model=settings.openai_embedding_model,
        api_key=settings.openai_api_key,
    )


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch embed a list of texts."""
    model = get_embedding_model()
    return await model.aembed_documents(texts)


async def embed_query(query: str) -> list[float]:
    """Embed a single query string."""
    model = get_embedding_model()
    return await model.aembed_query(query)
