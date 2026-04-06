"""
app/models/schemas.py
All request / response Pydantic models.
"""
from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field


# ─────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────

class Intent(str, Enum):
    QUESTION = "question"
    COMPLAINT = "complaint"
    REQUEST = "request"
    FEEDBACK = "feedback"
    CHECK_STATUS = "check_status"
    GENERAL_QUERY = "general_query"
    UNKNOWN = "unknown"


class Emotion(str, Enum):
    HAPPY = "happy"
    NEUTRAL = "neutral"
    FRUSTRATED = "frustrated"
    ANGRY = "angry"


class ResponseTone(str, Enum):
    FORMAL = "formal"
    EMPATHETIC = "empathetic"
    URGENT = "urgent"
    FRIENDLY = "friendly"


# ─────────────────────────────────────────────
# Document Upload
# ─────────────────────────────────────────────

class DocumentUploadRequest(BaseModel):
    userId: str = Field(..., description="Unique user identifier")
    documentId: str = Field(..., description="Unique document identifier")
    text: str = Field(..., description="Raw document text to ingest")
    metadata: Optional[dict[str, Any]] = Field(default_factory=dict)

    model_config = {
        "json_schema_extra": {
            "example": {
                "userId": "user_001",
                "documentId": "doc_001",
                "text": "Returns are accepted within 7 days of delivery. Refunds are processed within 5 business days.",
                "metadata": {"source": "policy_doc", "version": "v2"}
            }
        }
    }


class DocumentUploadResponse(BaseModel):
    success: bool
    documentId: str
    chunksCreated: int
    message: str


# ─────────────────────────────────────────────
# Query (DocAssist+)
# ─────────────────────────────────────────────

class QueryRequest(BaseModel):
    userId: str
    query: str
    documentId: Optional[str] = None   # None = search across all user docs

    model_config = {
        "json_schema_extra": {
            "example": {
                "userId": "user_001",
                "query": "This is ridiculous, my refund is still not processed"
            }
        }
    }


class RetrievedChunk(BaseModel):
    text: str
    documentId: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    intent: Intent
    emotion: Emotion
    tone_used: ResponseTone
    retrieved_chunks: list[RetrievedChunk]
    confidence: float
    fallback_triggered: bool = False


# ─────────────────────────────────────────────
# VoiceBot Chat
# ─────────────────────────────────────────────

class ChatRequest(BaseModel):
    sessionId: str = Field(..., description="Session ID for multi-turn memory")
    userId: str
    message: str

    model_config = {
        "json_schema_extra": {
            "example": {
                "sessionId": "sess_001",
                "userId": "user_001",
                "message": "Check my loan status"
            }
        }
    }


class SlotValues(BaseModel):
    loan_id: Optional[str] = None
    complaint_id: Optional[str] = None
    order_id: Optional[str] = None


class ChatResponse(BaseModel):
    sessionId: str
    response: str
    intent: Intent
    slots: SlotValues
    context_switched: bool = False
    escalate_to_agent: bool = False
