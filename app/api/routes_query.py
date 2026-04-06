"""
app/api/routes_query.py
POST /query
"""
import logging
from fastapi import APIRouter, HTTPException

from app.models.schemas import QueryRequest, QueryResponse, RetrievedChunk
from app.models.state import QueryState
from app.graph.query_graph import query_graph

router = APIRouter(prefix="", tags=["Query"])
logger = logging.getLogger(__name__)


@router.post("/query", response_model=QueryResponse)
async def query_document(body: QueryRequest) -> QueryResponse:

    initial_state: QueryState = {
        "user_id": body.userId,
        "document_id": body.documentId,
        "query": body.query,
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

    try:
        final_state = await query_graph.ainvoke(initial_state)
    except Exception as e:
        logger.exception(f"Query graph failed: {e}")
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")

    return QueryResponse(
        answer=final_state["answer"],
        intent=final_state["intent"],
        emotion=final_state["emotion"],
        tone_used=final_state["tone"],
        retrieved_chunks=[
            RetrievedChunk(**c) for c in final_state["retrieved_chunks"]
        ],
        confidence=final_state["intent_confidence"],
        fallback_triggered=final_state["fallback_triggered"],
    )
