"""
tests/test_ingestion.py
Unit tests for the document ingestion pipeline.
Uses mocks so no real OpenAI/Pinecone calls are made.
"""
import pytest
from unittest.mock import AsyncMock, patch

from app.models.state import IngestionState
from app.graph.ingestion_graph import (
    node_extract_text,
    node_chunk_text,
    node_generate_embeddings,
    node_store_vectors,
)


SAMPLE_TEXT = (
    "Returns are accepted within 7 days of delivery. "
    "Refunds are processed within 5 business days. "
    "To initiate a return, please contact our support team with your order number."
)

BASE_STATE: IngestionState = {
    "user_id": "user_001",
    "document_id": "doc_001",
    "raw_text": SAMPLE_TEXT,
    "metadata": {},
    "chunks": [],
    "embeddings": [],
    "chunks_stored": 0,
    "error": None,
}


# ─────────────────────────────────────────────
# node_extract_text
# ─────────────────────────────────────────────

@pytest.mark.asyncio
async def test_extract_text_success():
    result = await node_extract_text(BASE_STATE)
    assert result["error"] is None
    assert result["raw_text"] == SAMPLE_TEXT.strip()


@pytest.mark.asyncio
async def test_extract_text_empty():
    state = {**BASE_STATE, "raw_text": "   "}
    result = await node_extract_text(state)
    assert result["error"] is not None
    assert "Empty" in result["error"]


# ─────────────────────────────────────────────
# node_chunk_text
# ─────────────────────────────────────────────

@pytest.mark.asyncio
async def test_chunk_text_produces_chunks():
    result = await node_chunk_text(BASE_STATE)
    assert len(result["chunks"]) >= 1
    assert all(isinstance(c, str) for c in result["chunks"])


@pytest.mark.asyncio
async def test_chunk_text_skips_on_error():
    state = {**BASE_STATE, "error": "previous error"}
    result = await node_chunk_text(state)
    assert result["chunks"] == []  # unchanged


# ─────────────────────────────────────────────
# node_generate_embeddings
# ─────────────────────────────────────────────

@pytest.mark.asyncio
@patch("app.graph.ingestion_graph.embed_texts", new_callable=AsyncMock)
async def test_generate_embeddings(mock_embed):
    mock_embed.return_value = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    state = {**BASE_STATE, "chunks": ["chunk one", "chunk two"]}
    result = await node_generate_embeddings(state)
    assert len(result["embeddings"]) == 2
    mock_embed.assert_called_once_with(["chunk one", "chunk two"])


# ─────────────────────────────────────────────
# node_store_vectors
# ─────────────────────────────────────────────

@pytest.mark.asyncio
@patch("app.graph.ingestion_graph.store_chunks", new_callable=AsyncMock)
async def test_store_vectors(mock_store):
    mock_store.return_value = 2
    state = {
        **BASE_STATE,
        "chunks": ["chunk one", "chunk two"],
        "embeddings": [[0.1] * 3, [0.2] * 3],
    }
    result = await node_store_vectors(state)
    assert result["chunks_stored"] == 2
    mock_store.assert_called_once()


# ─────────────────────────────────────────────
# Full graph integration (mocked externals)
# ─────────────────────────────────────────────

@pytest.mark.asyncio
@patch("app.graph.ingestion_graph.store_chunks", new_callable=AsyncMock)
@patch("app.graph.ingestion_graph.embed_texts", new_callable=AsyncMock)
async def test_full_ingestion_graph(mock_embed, mock_store):
    mock_embed.return_value = [[0.1, 0.2, 0.3]]
    mock_store.return_value = 1

    from app.graph.ingestion_graph import ingestion_graph
    final = await ingestion_graph.ainvoke(BASE_STATE)

    assert final["error"] is None
    assert final["chunks_stored"] == 1
