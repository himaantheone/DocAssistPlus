"""
app/api/routes_documents.py
POST /documents/upload
"""
import logging
from fastapi import APIRouter, HTTPException

from app.models.schemas import DocumentUploadRequest, DocumentUploadResponse
from app.models.state import IngestionState
from app.graph.ingestion_graph import ingestion_graph

router = APIRouter(prefix="/documents", tags=["Documents"])
logger = logging.getLogger(__name__)


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(body: DocumentUploadRequest) -> DocumentUploadResponse:

    initial_state: IngestionState = {
        "user_id": body.userId,
        "document_id": body.documentId,
        "raw_text": body.text,
        "metadata": body.metadata or {},
        "chunks": [],
        "embeddings": [],
        "chunks_stored": 0,
        "error": None,
    }

    try:
        final_state = await ingestion_graph.ainvoke(initial_state)
    except Exception as e:
        logger.exception(f"Ingestion graph failed: {e}")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

    if final_state.get("error"):
        raise HTTPException(status_code=422, detail=final_state["error"])

    return DocumentUploadResponse(
        success=True,
        documentId=body.documentId,
        chunksCreated=final_state["chunks_stored"],
        message=f"Document ingested successfully. {final_state['chunks_stored']} chunks stored.",
    )
