"""
app/graph/ingestion_graph.py

LangGraph for document ingestion
"""
import logging
from langgraph.graph import StateGraph, END

from app.models.state import IngestionState
from app.utils.chunker import chunk_text
from app.services.embeddings import embed_texts
from app.services.vector_store import store_chunks

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Nodes
# ─────────────────────────────────────────────

async def node_extract_text(state: IngestionState) -> IngestionState:
    """
    Node 1: Text extraction.
    In production this would handle PDF/DOCX/HTML via Unstructured.
    Here we accept raw text directly (extraction done before graph entry).
    """
    logger.info(f"[Ingestion] Extracting text for doc {state['document_id']}")
    text = state["raw_text"].strip()
    if not text:
        return {**state, "error": "Empty document text provided"}
    return {**state, "raw_text": text}


async def node_chunk_text(state: IngestionState) -> IngestionState:
    """Node 2: Split text into overlapping chunks."""
    if state.get("error"):
        return state

    chunks = chunk_text(state["raw_text"])
    logger.info(f"[Ingestion] Created {len(chunks)} chunks for doc {state['document_id']}")

    if not chunks:
        return {**state, "error": "Text chunking produced no chunks"}
    return {**state, "chunks": chunks}


async def node_generate_embeddings(state: IngestionState) -> IngestionState:
    """Node 3: Embed all chunks in a single batched API call."""
    if state.get("error"):
        return state

    logger.info(f"[Ingestion] Embedding {len(state['chunks'])} chunks")
    embeddings = await embed_texts(state["chunks"])
    return {**state, "embeddings": embeddings}


async def node_store_vectors(state: IngestionState) -> IngestionState:
    """Node 4: Upsert chunks + embeddings into Pinecone."""
    if state.get("error"):
        return state

    count = await store_chunks(
        user_id=state["user_id"],
        document_id=state["document_id"],
        chunks=state["chunks"],
        embeddings=state["embeddings"],
        metadata=state.get("metadata", {}),
    )
    logger.info(f"[Ingestion] Stored {count} chunks for doc {state['document_id']}")
    return {**state, "chunks_stored": count}


# ─────────────────────────────────────────────
# Conditional edge: abort on error
# ─────────────────────────────────────────────

def route_on_error(state: IngestionState) -> str:
    return "end" if state.get("error") else "continue"


# ─────────────────────────────────────────────
# Build graph
# ─────────────────────────────────────────────

def build_ingestion_graph() -> StateGraph:
    graph = StateGraph(IngestionState)

    graph.add_node("extract_text", node_extract_text)
    graph.add_node("chunk_text", node_chunk_text)
    graph.add_node("generate_embeddings", node_generate_embeddings)
    graph.add_node("store_vectors", node_store_vectors)

    graph.set_entry_point("extract_text")

    graph.add_conditional_edges(
        "extract_text",
        route_on_error,
        {"end": END, "continue": "chunk_text"},
    )
    graph.add_conditional_edges(
        "chunk_text",
        route_on_error,
        {"end": END, "continue": "generate_embeddings"},
    )
    graph.add_edge("generate_embeddings", "store_vectors")
    graph.add_edge("store_vectors", END)

    return graph.compile()


ingestion_graph = build_ingestion_graph()
