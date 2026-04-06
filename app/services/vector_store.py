"""
app/services/vector_store.py
Pinecone vector store wrapper.
"""
from functools import lru_cache

from pinecone import Pinecone, ServerlessSpec

from app.core.config import get_settings
from app.services.embeddings import embed_query


@lru_cache
def _get_pinecone_index():
    """
    Returns a Pinecone Index object.
    Creates the index if it doesn't exist (first run only).
    """
    settings = get_settings()
    pc = Pinecone(api_key=settings.pinecone_api_key)

    # Create index if it doesn't exist
    existing = [idx.name for idx in pc.list_indexes()]
    if settings.pinecone_index_name not in existing:
        pc.create_index(
            name=settings.pinecone_index_name,
            dimension=1536,                     # text-embedding-3-small dimensions
            metric="cosine",
            spec=ServerlessSpec(
                cloud=settings.pinecone_cloud,
                region=settings.pinecone_region,
            ),
        )

    return pc.Index(settings.pinecone_index_name)


async def store_chunks(
    user_id: str,
    document_id: str,
    chunks: list[str],
    embeddings: list[list[float]],
    metadata: dict | None = None,
) -> int:
    """
    Upsert chunks into Pinecone. Returns count stored.

    Namespace = userId → each user's vectors are completely isolated.
    documentId stored in metadata for optional per-doc filtering.
    """
    index = _get_pinecone_index()

    vectors = [
        {
            "id": f"{document_id}_chunk_{i}",
            "values": embedding,
            "metadata": {
                "text": chunk,                  # store raw text in metadata for retrieval
                "userId": user_id,
                "documentId": document_id,
                **(metadata or {}),
            },
        }
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings))
    ]

    # Pinecone recommends batches of 100 max
    batch_size = 100
    for i in range(0, len(vectors), batch_size):
        index.upsert(
            vectors=vectors[i : i + batch_size],
            namespace=user_id,                  # namespace isolates per user
        )

    return len(chunks)


async def retrieve_chunks(
    user_id: str,
    query: str,
    document_id: str | None = None,
    top_k: int | None = None,
) -> list[dict]:
    """
    Retrieve top-K chunks for a query from the user's namespace.
    Optionally filtered to a specific documentId via metadata filter.
    """
    settings = get_settings()
    index = _get_pinecone_index()
    query_embedding = await embed_query(query)

    # Metadata filter — only apply if specific document requested
    metadata_filter = None
    if document_id:
        metadata_filter = {"documentId": {"$eq": document_id}}

    results = index.query(
        vector=query_embedding,
        top_k=top_k or settings.top_k,
        namespace=user_id,                      # scoped to this user only
        filter=metadata_filter,
        include_metadata=True,
    )

    chunks = []
    for match in results["matches"]:
        chunks.append(
            {
                "text": match["metadata"].get("text", ""),
                "documentId": match["metadata"].get("documentId", ""),
                "score": round(match["score"], 4),  # Pinecone returns similarity directly
            }
        )
    return chunks
