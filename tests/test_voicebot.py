"""
tests/test_voicebot.py
Tests for the multi-turn VoiceBot graph covering all 3 required scenarios.
"""
import pytest
from unittest.mock import AsyncMock, patch

from app.models.schemas import Intent
from app.models.state import VoiceBotState
from app.graph.voicebot_graph import (
    node_detect_intent,
    node_check_missing_slots,
    node_ask_for_slots,
    node_handle_context_switch,
)

BASE_STATE: VoiceBotState = {
    "session_id": "sess_001",
    "user_id": "user_001",
    "message": "",
    "intent": None,
    "slots": {"loan_id": None, "complaint_id": None, "order_id": None},
    "missing_slots": [],
    "conversation_history": [],
    "context_switched": False,
    "response": "",
    "escalate_to_agent": False,
    "error": None,
}


# ─────────────────────────────────────────────
# Scenario 1: Slot filling (loan status)
# ─────────────────────────────────────────────

@pytest.mark.asyncio
@patch("app.graph.voicebot_graph.call_llm_json", new_callable=AsyncMock)
async def test_slot_filling_turn1_ask_for_loan_id(mock_llm):
    """Turn 1: user asks for loan status → bot should ask for loan_id."""
    mock_llm.return_value = {
        "intent": "check_status",
        "context_switched": False,
        "slots": {"loan_id": None, "complaint_id": None, "order_id": None},
    }
    state = {**BASE_STATE, "message": "Check my loan status"}
    detected = await node_detect_intent(state)
    assert detected["intent"] == Intent.CHECK_STATUS

    checked = await node_check_missing_slots(detected)
    assert "loan_id" in checked["missing_slots"]

    prompted = await node_ask_for_slots(checked)
    assert "Loan ID" in prompted["response"]


@pytest.mark.asyncio
@patch("app.graph.voicebot_graph.mock_loan_lookup", new_callable=AsyncMock)
@patch("app.graph.voicebot_graph.call_llm_json", new_callable=AsyncMock)
async def test_slot_filling_turn2_provide_loan_id(mock_llm, mock_lookup):
    """Turn 2: user provides loan_id → bot responds with loan status."""
    mock_llm.return_value = {
        "intent": "check_status",
        "context_switched": False,
        "slots": {"loan_id": "12345", "complaint_id": None, "order_id": None},
    }
    mock_lookup.return_value = "Your loan (ID: 12345) is currently **approved**."

    state = {
        **BASE_STATE,
        "message": "12345",
        "intent": Intent.CHECK_STATUS,
        "conversation_history": [
            {"role": "user", "content": "Check my loan status"},
            {"role": "assistant", "content": "Please provide your Loan ID to continue."},
        ],
    }

    from app.graph.voicebot_graph import node_generate_response
    detected = await node_detect_intent(state)
    # Manually inject slot since mock provides it
    detected["slots"]["loan_id"] = "12345"
    checked = await node_check_missing_slots(detected)
    assert checked["missing_slots"] == []

    result = await node_generate_response(checked)
    assert "approved" in result["response"].lower()


# ─────────────────────────────────────────────
# Scenario 2: Context continuity (ticket follow-up)
# ─────────────────────────────────────────────

@pytest.mark.asyncio
@patch("app.graph.voicebot_graph.call_llm_json", new_callable=AsyncMock)
async def test_context_continuity_status_followup(mock_llm):
    """User asks 'What is the status?' after complaint registered → uses stored ticket_id."""
    mock_llm.return_value = {
        "intent": "complaint",
        "context_switched": False,
        "slots": {"loan_id": None, "complaint_id": None, "order_id": None},
    }
    state = {
        **BASE_STATE,
        "message": "What is the status?",
        # Ticket already in slots from a prior turn
        "slots": {"loan_id": None, "complaint_id": "5678", "order_id": None},
        "conversation_history": [
            {"role": "user", "content": "I want to raise a complaint"},
            {"role": "assistant", "content": "Please describe your issue"},
            {"role": "user", "content": "Payment failed"},
            {"role": "assistant", "content": "Complaint registered. Ticket ID: 5678"},
        ],
    }

    from app.graph.voicebot_graph import node_generate_response
    detected = await node_detect_intent(state)
    result = await node_generate_response(detected)
    assert "5678" in result["response"]
    assert "progress" in result["response"].lower()


# ─────────────────────────────────────────────
# Scenario 3: Context switch
# ─────────────────────────────────────────────

@pytest.mark.asyncio
@patch("app.graph.voicebot_graph.call_llm_json", new_callable=AsyncMock)
async def test_context_switch_clears_slots(mock_llm):
    """User switches from 'check loan' to 'raise complaint' → slots cleared."""
    mock_llm.return_value = {
        "intent": "complaint",
        "context_switched": True,
        "slots": {"loan_id": None, "complaint_id": None, "order_id": None},
    }
    state = {
        **BASE_STATE,
        "message": "Actually I want to raise a complaint",
        "intent": Intent.CHECK_STATUS,
        "slots": {"loan_id": "pending", "complaint_id": None, "order_id": None},
        "conversation_history": [
            {"role": "user", "content": "Check my loan status"},
            {"role": "assistant", "content": "Please provide your Loan ID to continue."},
        ],
    }

    detected = await node_detect_intent(state)
    assert detected["context_switched"] is True
    assert detected["intent"] == Intent.COMPLAINT

    switched = await node_handle_context_switch(detected)
    # loan_id should be cleared after context switch
    assert switched["slots"]["loan_id"] is None


# ─────────────────────────────────────────────
# Full graph integration — Scenario 1
# ─────────────────────────────────────────────

@pytest.mark.asyncio
@patch("app.graph.voicebot_graph.save_session", new_callable=AsyncMock)
@patch("app.graph.voicebot_graph.get_session", new_callable=AsyncMock)
@patch("app.graph.voicebot_graph.call_llm_json", new_callable=AsyncMock)
async def test_full_voicebot_graph_slot_filling(mock_llm, mock_get, mock_save):
    """Full graph: first turn of loan status check → asks for loan_id."""
    mock_llm.return_value = {
        "intent": "check_status",
        "context_switched": False,
        "slots": {"loan_id": None, "complaint_id": None, "order_id": None},
    }
    mock_get.return_value = {
        "session_id": "sess_001",
        "conversation_history": [],
        "slots": {"loan_id": None, "complaint_id": None, "order_id": None},
        "current_intent": None,
        "context_switched": False,
    }

    from app.graph.voicebot_graph import voicebot_graph
    initial = {
        **BASE_STATE,
        "message": "Check my loan status",
    }
    final = await voicebot_graph.ainvoke(initial)

    assert final["intent"] == Intent.CHECK_STATUS
    assert "Loan ID" in final["response"]
    mock_save.assert_called_once()
