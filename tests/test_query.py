"""
tests/test_query.py
Unit + integration tests for the query graph.
"""
import pytest
from unittest.mock import AsyncMock, patch

from app.models.schemas import Emotion, Intent, ResponseTone
from app.models.state import QueryState
from app.graph.query_graph import (
    node_detect_intent_emotion,
    node_retrieve_chunks,
    node_select_tone,
    node_generate_response,
    map_tone,
)

BASE_STATE: QueryState = {
    "user_id": "user_001",
    "document_id": None,
    "query": "What is your return policy?",
    "intent": None,
    "emotion": None,
    "intent_confidence": 0.0,
    "retrieved_chunks": [],
    "context_text": "",
    "tone": None,
    "answer": "",
    "fallback_triggered": False,
    "error": None,
}

ANGRY_STATE: QueryState = {
    **BASE_STATE,
    "query": "This is ridiculous, my refund is still not processed",
}


# ─────────────────────────────────────────────
# Tone mapping
# ─────────────────────────────────────────────

def test_tone_map_angry_complaint():
    assert map_tone(Intent.COMPLAINT, Emotion.ANGRY) == ResponseTone.URGENT

def test_tone_map_frustrated_complaint():
    assert map_tone(Intent.COMPLAINT, Emotion.FRUSTRATED) == ResponseTone.EMPATHETIC

def test_tone_map_neutral_question():
    assert map_tone(Intent.QUESTION, Emotion.NEUTRAL) == ResponseTone.FORMAL

def test_tone_map_happy_question():
    assert map_tone(Intent.QUESTION, Emotion.HAPPY) == ResponseTone.FRIENDLY

def test_tone_map_default_fallback():
    # Unregistered combination falls back to FORMAL
    assert map_tone(Intent.UNKNOWN, Emotion.NEUTRAL) == ResponseTone.FORMAL


# ─────────────────────────────────────────────
# Intent / Emotion detection
# ─────────────────────────────────────────────

@pytest.mark.asyncio
@patch("app.graph.query_graph.call_llm_json", new_callable=AsyncMock)
async def test_detect_intent_question(mock_llm):
    mock_llm.return_value = {
        "intent": "question",
        "emotion": "neutral",
        "intent_confidence": 0.95,
    }
    result = await node_detect_intent_emotion(BASE_STATE)
    assert result["intent"] == Intent.QUESTION
    assert result["emotion"] == Emotion.NEUTRAL
    assert result["intent_confidence"] == 0.95


@pytest.mark.asyncio
@patch("app.graph.query_graph.call_llm_json", new_callable=AsyncMock)
async def test_detect_intent_angry_complaint(mock_llm):
    mock_llm.return_value = {
        "intent": "complaint",
        "emotion": "angry",
        "intent_confidence": 0.91,
    }
    result = await node_detect_intent_emotion(ANGRY_STATE)
    assert result["intent"] == Intent.COMPLAINT
    assert result["emotion"] == Emotion.ANGRY


@pytest.mark.asyncio
@patch("app.graph.query_graph.call_llm_json", new_callable=AsyncMock)
async def test_detect_intent_llm_failure(mock_llm):
    """When LLM fails, fall back to UNKNOWN/NEUTRAL gracefully."""
    mock_llm.side_effect = Exception("API timeout")
    result = await node_detect_intent_emotion(BASE_STATE)
    assert result["intent"] == Intent.UNKNOWN
    assert result["emotion"] == Emotion.NEUTRAL
    assert result["intent_confidence"] == 0.0


# ─────────────────────────────────────────────
# Chunk retrieval
# ─────────────────────────────────────────────

@pytest.mark.asyncio
@patch("app.graph.query_graph.retrieve_chunks", new_callable=AsyncMock)
async def test_retrieve_chunks(mock_retrieve):
    mock_retrieve.return_value = [
        {"text": "Returns accepted within 7 days.", "documentId": "doc_001", "score": 0.92},
        {"text": "Refunds processed within 5 business days.", "documentId": "doc_001", "score": 0.88},
    ]
    result = await node_retrieve_chunks(BASE_STATE)
    assert len(result["retrieved_chunks"]) == 2
    assert "Returns accepted" in result["context_text"]


@pytest.mark.asyncio
@patch("app.graph.query_graph.retrieve_chunks", new_callable=AsyncMock)
async def test_retrieve_chunks_empty(mock_retrieve):
    mock_retrieve.return_value = []
    result = await node_retrieve_chunks(BASE_STATE)
    assert result["context_text"] == ""


# ─────────────────────────────────────────────
# Tone selection
# ─────────────────────────────────────────────

@pytest.mark.asyncio
async def test_select_tone_formal():
    state = {**BASE_STATE, "intent": Intent.QUESTION, "emotion": Emotion.NEUTRAL}
    result = await node_select_tone(state)
    assert result["tone"] == ResponseTone.FORMAL


@pytest.mark.asyncio
async def test_select_tone_urgent():
    state = {**BASE_STATE, "intent": Intent.COMPLAINT, "emotion": Emotion.ANGRY}
    result = await node_select_tone(state)
    assert result["tone"] == ResponseTone.URGENT


# ─────────────────────────────────────────────
# Response generation
# ─────────────────────────────────────────────

@pytest.mark.asyncio
async def test_generate_response_no_context():
    """Empty context → fallback response triggered."""
    state = {
        **BASE_STATE,
        "intent": Intent.QUESTION,
        "emotion": Emotion.NEUTRAL,
        "intent_confidence": 0.9,
        "tone": ResponseTone.FORMAL,
        "context_text": "",
    }
    result = await node_generate_response(state)
    assert result["fallback_triggered"] is True
    assert "couldn't find" in result["answer"].lower()


@pytest.mark.asyncio
@patch("app.graph.query_graph.call_llm", new_callable=AsyncMock)
async def test_generate_response_with_context(mock_llm):
    mock_llm.return_value = "Returns are accepted within 7 days of delivery."
    state = {
        **BASE_STATE,
        "intent": Intent.QUESTION,
        "emotion": Emotion.NEUTRAL,
        "intent_confidence": 0.9,
        "tone": ResponseTone.FORMAL,
        "context_text": "Returns are accepted within 7 days of delivery.",
    }
    result = await node_generate_response(state)
    assert result["fallback_triggered"] is False
    assert "7 days" in result["answer"]


@pytest.mark.asyncio
@patch("app.graph.query_graph.call_llm", new_callable=AsyncMock)
async def test_generate_response_low_confidence_note(mock_llm):
    """Low confidence appends clarification note."""
    mock_llm.return_value = "Refunds take 5 business days."
    state = {
        **BASE_STATE,
        "intent": Intent.QUESTION,
        "emotion": Emotion.NEUTRAL,
        "intent_confidence": 0.4,   # below 0.6 threshold
        "tone": ResponseTone.FORMAL,
        "context_text": "Refunds processed within 5 business days.",
    }
    result = await node_generate_response(state)
    assert result["fallback_triggered"] is True
    assert "rephrase" in result["answer"].lower()


# ─────────────────────────────────────────────
# Full graph (mocked)
# ─────────────────────────────────────────────

@pytest.mark.asyncio
@patch("app.graph.query_graph.call_llm", new_callable=AsyncMock)
@patch("app.graph.query_graph.retrieve_chunks", new_callable=AsyncMock)
@patch("app.graph.query_graph.call_llm_json", new_callable=AsyncMock)
async def test_full_query_graph(mock_json, mock_retrieve, mock_llm):
    mock_json.return_value = {"intent": "question", "emotion": "neutral", "intent_confidence": 0.9}
    mock_retrieve.return_value = [
        {"text": "Returns accepted within 7 days.", "documentId": "doc_001", "score": 0.92}
    ]
    mock_llm.return_value = "Returns are accepted within 7 days of delivery."

    from app.graph.query_graph import query_graph
    final = await query_graph.ainvoke(BASE_STATE)

    assert final["intent"] == Intent.QUESTION
    assert final["emotion"] == Emotion.NEUTRAL
    assert final["tone"] == ResponseTone.FORMAL
    assert "7 days" in final["answer"]
    assert final["fallback_triggered"] is False
