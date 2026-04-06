"""
app/graph/query_graph.py

LangGraph for query processing
"""
import logging
from langgraph.graph import StateGraph, END

from app.models.state import QueryState
from app.models.schemas import Emotion, Intent, ResponseTone
from app.services.vector_store import retrieve_chunks
from app.services.llm_service import call_llm_json, call_llm

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Prompts
# ─────────────────────────────────────────────

INTENT_EMOTION_SYSTEM = """You are a classifier. Given a user message, return ONLY a JSON object with:
{
  "intent": one of ["question", "complaint", "request", "feedback", "check_status", "general_query", "unknown"],
  "emotion": one of ["happy", "neutral", "frustrated", "angry"],
  "intent_confidence": float between 0.0 and 1.0
}
No other text. No markdown."""

RESPONSE_SYSTEM_TEMPLATES = {
    ResponseTone.FORMAL: (
        "You are a professional customer support assistant. "
        "Answer concisely using only the provided context. "
        "If the answer is not in the context, say so clearly."
    ),
    ResponseTone.EMPATHETIC: (
        "You are a warm, empathetic customer support assistant. "
        "Acknowledge the customer's frustration first, then answer using the provided context. "
        "Keep your tone calm, caring, and solution-focused."
    ),
    ResponseTone.URGENT: (
        "You are a customer support specialist handling an urgent escalation. "
        "Acknowledge the customer's anger sincerely and apologise. "
        "Provide a direct resolution path using the provided context. "
        "Offer to escalate to a senior agent if needed."
    ),
    ResponseTone.FRIENDLY: (
        "You are a friendly, helpful customer support assistant. "
        "Answer the customer's question warmly using the provided context."
    ),
}


# ─────────────────────────────────────────────
# Tone mapping: (intent, emotion) → ResponseTone
# ─────────────────────────────────────────────

TONE_MAP: dict[tuple[Intent, Emotion], ResponseTone] = {
    # Angry overrides everything
    (Intent.COMPLAINT, Emotion.ANGRY): ResponseTone.URGENT,
    (Intent.REQUEST, Emotion.ANGRY): ResponseTone.URGENT,
    (Intent.QUESTION, Emotion.ANGRY): ResponseTone.URGENT,
    # Frustrated → empathetic
    (Intent.COMPLAINT, Emotion.FRUSTRATED): ResponseTone.EMPATHETIC,
    (Intent.REQUEST, Emotion.FRUSTRATED): ResponseTone.EMPATHETIC,
    # Happy / neutral → friendly / formal
    (Intent.QUESTION, Emotion.HAPPY): ResponseTone.FRIENDLY,
    (Intent.QUESTION, Emotion.NEUTRAL): ResponseTone.FORMAL,
    (Intent.FEEDBACK, Emotion.HAPPY): ResponseTone.FRIENDLY,
    (Intent.FEEDBACK, Emotion.NEUTRAL): ResponseTone.FORMAL,
}

DEFAULT_TONE = ResponseTone.FORMAL


def map_tone(intent: Intent, emotion: Emotion) -> ResponseTone:
    return TONE_MAP.get((intent, emotion), DEFAULT_TONE)


# ─────────────────────────────────────────────
# Nodes
# ─────────────────────────────────────────────

async def node_detect_intent_emotion(state: QueryState) -> QueryState:
    """Single LLM call: classify intent + emotion simultaneously."""
    try:
        result = await call_llm_json(
            system_prompt=INTENT_EMOTION_SYSTEM,
            user_prompt=state["query"],
        )
        intent = Intent(result.get("intent", Intent.UNKNOWN))
        emotion = Emotion(result.get("emotion", Emotion.NEUTRAL))
        confidence = float(result.get("intent_confidence", 0.5))
    except Exception as e:
        logger.warning(f"Intent/emotion detection failed: {e}")
        intent, emotion, confidence = Intent.UNKNOWN, Emotion.NEUTRAL, 0.0

    logger.info(f"[Query] intent={intent} emotion={emotion} conf={confidence:.2f}")
    return {**state, "intent": intent, "emotion": emotion, "intent_confidence": confidence}


async def node_retrieve_chunks(state: QueryState) -> QueryState:
    """Retrieve top-K relevant chunks from Pinecone."""
    chunks = await retrieve_chunks(
        user_id=state["user_id"],
        query=state["query"],
        document_id=state.get("document_id"),
    )

    context_text = "\n\n".join(c["text"] for c in chunks)
    logger.info(f"[Query] Retrieved {len(chunks)} chunks")
    return {**state, "retrieved_chunks": chunks, "context_text": context_text}


async def node_select_tone(state: QueryState) -> QueryState:
    """Deterministically select response tone from intent + emotion."""
    tone = map_tone(state["intent"], state["emotion"])
    return {**state, "tone": tone}


async def node_generate_response(state: QueryState) -> QueryState:
    """Generate the final answer using tone-aware prompt + retrieved context."""
    # Handle low confidence or empty context
    if not state["context_text"]:
        return {
            **state,
            "answer": (
                "I'm sorry, I couldn't find relevant information in your documents "
                "to answer this question. Please ensure the relevant document has been uploaded."
            ),
            "fallback_triggered": True,
        }

    system_prompt = RESPONSE_SYSTEM_TEMPLATES[state["tone"]]
    user_prompt = (
        f"Context:\n{state['context_text']}\n\n"
        f"User query: {state['query']}\n\n"
        "Answer:"
    )

    answer = await call_llm(system_prompt=system_prompt, user_prompt=user_prompt)

    # Low-confidence intent: append a clarification note
    fallback = state["intent_confidence"] < 0.6
    if fallback:
        answer += (
            "\n\n_(Note: I wasn't entirely sure what you were asking. "
            "Feel free to rephrase if this doesn't address your concern.)_"
        )

    return {**state, "answer": answer, "fallback_triggered": fallback}


# ─────────────────────────────────────────────
# Build graph
# ─────────────────────────────────────────────

def build_query_graph() -> StateGraph:
    graph = StateGraph(QueryState)

    graph.add_node("detect_intent_emotion", node_detect_intent_emotion)
    graph.add_node("retrieve_chunks", node_retrieve_chunks)
    graph.add_node("select_tone", node_select_tone)
    graph.add_node("generate_response", node_generate_response)

    graph.set_entry_point("detect_intent_emotion")
    graph.add_edge("detect_intent_emotion", "retrieve_chunks")
    graph.add_edge("retrieve_chunks", "select_tone")
    graph.add_edge("select_tone", "generate_response")
    graph.add_edge("generate_response", END)

    return graph.compile()


query_graph = build_query_graph()
