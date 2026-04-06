"""
app/models/state.py
TypedDict state objects for each LangGraph.
"""
from typing import Any, Optional
from typing_extensions import TypedDict
from app.models.schemas import Emotion, Intent, ResponseTone


# ─────────────────────────────────────────────
# Ingestion Graph State
# ─────────────────────────────────────────────

class IngestionState(TypedDict):
    user_id: str
    document_id: str
    raw_text: str
    metadata: dict[str, Any]
    chunks: list[str]
    embeddings: list[list[float]]
    chunks_stored: int
    error: Optional[str]


# ─────────────────────────────────────────────
# Query Graph State
# ─────────────────────────────────────────────

class QueryState(TypedDict):
    user_id: str
    document_id: Optional[str]
    query: str
    intent: Optional[Intent]
    emotion: Optional[Emotion]
    intent_confidence: float
    retrieved_chunks: list[dict[str, Any]]
    context_text: str
    tone: Optional[ResponseTone]
    answer: str
    fallback_triggered: bool
    error: Optional[str]


# ─────────────────────────────────────────────
# VoiceBot Graph State
# ─────────────────────────────────────────────

class VoiceBotState(TypedDict):
    session_id: str
    user_id: str
    message: str
    intent: Optional[Intent]
    slots: dict[str, Optional[str]]          # running slot values
    missing_slots: list[str]                  # slots still needed
    conversation_history: list[dict[str, str]]
    context_switched: bool
    response: str
    escalate_to_agent: bool
    error: Optional[str]
