"""
app/graph/voicebot_graph.py

LangGraph for multi-turn VoiceBot:

"""
import logging
import uuid
from langgraph.graph import StateGraph, END

from app.models.state import VoiceBotState
from app.models.schemas import Intent
from app.services.session_store import get_session, save_session
from app.services.llm_service import call_llm_json, call_llm

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Required slots per intent
# ─────────────────────────────────────────────

REQUIRED_SLOTS: dict[Intent, list[str]] = {
    Intent.CHECK_STATUS: ["loan_id"],
    Intent.COMPLAINT: [],               # complaint_id is generated, not input
    Intent.GENERAL_QUERY: [],
    Intent.QUESTION: [],
}

SLOT_PROMPTS = {
    "loan_id": "Please provide your Loan ID to continue.",
    "complaint_id": "Could you provide your complaint/ticket ID?",
    "order_id": "Please provide your Order ID.",
}

# ─────────────────────────────────────────────
# Prompts
# ─────────────────────────────────────────────

INTENT_SYSTEM = """You are a customer support intent classifier.
Given the conversation history and the latest user message, return ONLY this JSON:
{
  "intent": one of ["check_status", "complaint", "general_query", "question", "unknown"],
  "context_switched": true/false  (true if user explicitly changes topic mid-conversation),
  "slots": {
    "loan_id": string or null,
    "complaint_id": string or null,
    "order_id": string or null
  }
}
Extract any IDs or reference numbers mentioned. No other text. No markdown."""

RESPONSE_SYSTEM = """You are a helpful customer support voicebot.
Use the conversation history to maintain context.
Be concise, friendly, and accurate.
If you cannot help, offer to connect the user to a human agent.
Do NOT make up information. If you don't know something, say so."""


# ─────────────────────────────────────────────
# Mock backend lookups (replace with real DB)
# ─────────────────────────────────────────────

async def mock_loan_lookup(loan_id: str) -> str:
    statuses = {"12345": "approved", "99999": "under review", "11111": "rejected"}
    status = statuses.get(loan_id, "not found in our system")
    return f"Your loan (ID: {loan_id}) is currently **{status}**."


async def mock_register_complaint(description: str) -> str:
    ticket_id = str(uuid.uuid4())[:8].upper()
    return ticket_id


# ─────────────────────────────────────────────
# Nodes
# ─────────────────────────────────────────────

async def node_load_session(state: VoiceBotState) -> VoiceBotState:
    """Load existing session state from Redis/memory."""
    session = await get_session(state["session_id"])
    return {
        **state,
        "conversation_history": session.get("conversation_history", []),
        "slots": session.get("slots", {"loan_id": None, "complaint_id": None, "order_id": None}),
        "context_switched": False,
    }


async def node_detect_intent(state: VoiceBotState) -> VoiceBotState:
    """
    Detect intent from the current message + history.
    Also extracts any slot values mentioned in the message.
    """
    history_text = "\n".join(
        f"{m['role'].upper()}: {m['content']}"
        for m in state["conversation_history"][-6:]   # last 3 turns
    )
    user_prompt = f"Conversation so far:\n{history_text}\n\nLatest message: {state['message']}"

    try:
        result = await call_llm_json(INTENT_SYSTEM, user_prompt)
        intent = Intent(result.get("intent", Intent.UNKNOWN))
        context_switched = bool(result.get("context_switched", False))
        new_slots = result.get("slots", {})

        # Merge newly extracted slots into running slots
        merged_slots = {**state["slots"]}
        for k, v in new_slots.items():
            if v is not None:
                merged_slots[k] = v

    except Exception as e:
        logger.warning(f"[VoiceBot] Intent detection error: {e}")
        intent = Intent.UNKNOWN
        context_switched = False
        merged_slots = state["slots"]

    logger.info(f"[VoiceBot] intent={intent} switched={context_switched} slots={merged_slots}")
    return {
        **state,
        "intent": intent,
        "context_switched": context_switched,
        "slots": merged_slots,
    }


async def node_handle_context_switch(state: VoiceBotState) -> VoiceBotState:
    """
    If context switched, clear pending slots for the old intent
    and start fresh with the new intent.
    """
    if state["context_switched"]:
        logger.info("[VoiceBot] Context switch detected — resetting slots")
        cleared_slots = {k: None for k in state["slots"]}
        return {**state, "slots": cleared_slots}
    return state


async def node_check_missing_slots(state: VoiceBotState) -> VoiceBotState:
    """Determine which required slots are still missing."""
    intent = state.get("intent", Intent.UNKNOWN)
    required = REQUIRED_SLOTS.get(intent, [])
    missing = [s for s in required if not state["slots"].get(s)]
    return {**state, "missing_slots": missing}


async def node_ask_for_slots(state: VoiceBotState) -> VoiceBotState:
    """If slots are missing, prompt the user for the first missing one."""
    first_missing = state["missing_slots"][0]
    prompt = SLOT_PROMPTS.get(first_missing, f"Please provide your {first_missing}.")
    # Append bot turn to history
    updated_history = state["conversation_history"] + [
        {"role": "user", "content": state["message"]},
        {"role": "assistant", "content": prompt},
    ]
    return {**state, "response": prompt, "conversation_history": updated_history}


async def node_generate_response(state: VoiceBotState) -> VoiceBotState:
    """
    Generate response when all required slots are filled.
    Handles: check_status, complaint, general_query.
    """
    intent = state["intent"]
    slots = state["slots"]
    response = ""
    escalate = False

    # ── Intent-specific business logic ──
    if intent == Intent.CHECK_STATUS and slots.get("loan_id"):
        response = await mock_loan_lookup(slots["loan_id"])

    elif intent == Intent.COMPLAINT:
        # Check if this is a status follow-up on an existing complaint
        if slots.get("complaint_id"):
            response = f"Your complaint (Ticket {slots['complaint_id']}) is currently **in progress**. Our team will contact you within 24 hours."
        else:
            # Register a new complaint
            last_user_msg = state["message"]
            ticket_id = await mock_register_complaint(last_user_msg)
            slots["complaint_id"] = ticket_id
            response = f"Your complaint has been registered. Ticket ID: **{ticket_id}**. We'll resolve this within 2 business days."

    elif intent == Intent.UNKNOWN:
        response = "I'm sorry, I didn't quite understand that. Could you please rephrase?"

    else:
        # General LLM-driven response
        history_text = "\n".join(
            f"{m['role'].upper()}: {m['content']}"
            for m in state["conversation_history"][-6:]
        )
        user_prompt = (
            f"Conversation history:\n{history_text}\n\n"
            f"User: {state['message']}\n"
            "Assistant:"
        )
        response = await call_llm(RESPONSE_SYSTEM, user_prompt)
        # Safety: escalate if repeated unknown
        if not response or len(response) < 10:
            response = "I'm connecting you to a human agent for further assistance."
            escalate = True

    # Append to history
    updated_history = state["conversation_history"] + [
        {"role": "user", "content": state["message"]},
        {"role": "assistant", "content": response},
    ]

    return {
        **state,
        "response": response,
        "slots": slots,
        "conversation_history": updated_history,
        "escalate_to_agent": escalate,
    }


async def node_save_session(state: VoiceBotState) -> VoiceBotState:
    """Persist updated session back to Redis."""
    await save_session(
        state["session_id"],
        {
            "session_id": state["session_id"],
            "conversation_history": state["conversation_history"],
            "slots": state["slots"],
            "current_intent": state.get("intent"),
            "context_switched": state["context_switched"],
        },
    )
    return state


# ─────────────────────────────────────────────
# Routing
# ─────────────────────────────────────────────

def route_slots(state: VoiceBotState) -> str:
    """If slots are missing, ask for them; otherwise generate the response."""
    return "ask_for_slots" if state.get("missing_slots") else "generate_response"


# ─────────────────────────────────────────────
# Build graph
# ─────────────────────────────────────────────

def build_voicebot_graph() -> StateGraph:
    graph = StateGraph(VoiceBotState)

    graph.add_node("load_session", node_load_session)
    graph.add_node("detect_intent", node_detect_intent)
    graph.add_node("handle_context_switch", node_handle_context_switch)
    graph.add_node("check_missing_slots", node_check_missing_slots)
    graph.add_node("ask_for_slots", node_ask_for_slots)
    graph.add_node("generate_response", node_generate_response)
    graph.add_node("save_session", node_save_session)

    graph.set_entry_point("load_session")
    graph.add_edge("load_session", "detect_intent")
    graph.add_edge("detect_intent", "handle_context_switch")
    graph.add_edge("handle_context_switch", "check_missing_slots")

    graph.add_conditional_edges(
        "check_missing_slots",
        route_slots,
        {"ask_for_slots": "ask_for_slots", "generate_response": "generate_response"},
    )

    graph.add_edge("ask_for_slots", "save_session")
    graph.add_edge("generate_response", "save_session")
    graph.add_edge("save_session", END)

    return graph.compile()


voicebot_graph = build_voicebot_graph()
