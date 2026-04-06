"""
app/api/routes_chat.py
POST /chat  — multi-turn VoiceBot
POST /voice — mocked STT/TTS wrapper
"""
import logging
from fastapi import APIRouter, HTTPException

from app.models.schemas import ChatRequest, ChatResponse, SlotValues, Intent
from app.models.state import VoiceBotState
from app.graph.voicebot_graph import voicebot_graph

router = APIRouter(prefix="", tags=["VoiceBot"])
logger = logging.getLogger(__name__)


@router.post("/chat", response_model=ChatResponse)
async def chat(body: ChatRequest) -> ChatResponse:

    initial_state: VoiceBotState = {
        "session_id": body.sessionId,
        "user_id": body.userId,
        "message": body.message,
        "intent": None,
        "slots": {},
        "missing_slots": [],
        "conversation_history": [],
        "context_switched": False,
        "response": "",
        "escalate_to_agent": False,
        "error": None,
    }

    try:
        final_state = await voicebot_graph.ainvoke(initial_state)
    except Exception as e:
        logger.exception(f"VoiceBot graph failed: {e}")
        raise HTTPException(status_code=500, detail=f"Chat failed: {str(e)}")

    slots = final_state.get("slots", {})
    return ChatResponse(
        sessionId=body.sessionId,
        response=final_state["response"],
        intent=final_state.get("intent") or Intent.UNKNOWN,
        slots=SlotValues(
            loan_id=slots.get("loan_id"),
            complaint_id=slots.get("complaint_id"),
            order_id=slots.get("order_id"),
        ),
        context_switched=final_state.get("context_switched", False),
        escalate_to_agent=final_state.get("escalate_to_agent", False),
    )


@router.post("/voice", response_model=ChatResponse)
async def voice_chat(body: ChatRequest) -> ChatResponse:
    """
    Voice endpoint — mocked STT/TTS.

    In production:
      - STT: Whisper API (OpenAI) or Deepgram — convert audio bytes → text
      - TTS: ElevenLabs or OpenAI TTS — convert response text → audio bytes
      - Here: we accept text directly and return text (mock mode)

    To enable real STT/TTS:
      1. Accept audio/multipart input instead of JSON
      2. Call Whisper to transcribe → set body.message
      3. Run the same chat graph
      4. Convert response text → audio and stream back
    """
    logger.info(f"[Voice] Mock STT — treating text input as transcribed audio")
    # Re-use the same chat logic
    return await chat(body)
