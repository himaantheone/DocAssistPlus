"""
app/services/session_store.py
Redis-backed session store for multi-turn VoiceBot conversations.
Falls back to in-memory dict when Redis is unavailable (dev mode).
"""
import json
import logging
from typing import Optional

import redis.asyncio as aioredis

from app.core.config import get_settings

logger = logging.getLogger(__name__)

# In-memory fallback (dev/test only)
_memory_store: dict[str, str] = {}


async def _get_redis() -> Optional[aioredis.Redis]:
    try:
        settings = get_settings()
        client = aioredis.from_url(settings.redis_url, decode_responses=True)
        await client.ping()
        return client
    except Exception as e:
        logger.warning(f"Redis unavailable, using in-memory store: {e}")
        return None


async def get_session(session_id: str) -> dict:
    """Load session data or return empty state."""
    settings = get_settings()
    redis = await _get_redis()
    raw = None

    if redis:
        raw = await redis.get(f"session:{session_id}")
        await redis.aclose()
    else:
        raw = _memory_store.get(f"session:{session_id}")

    if raw:
        return json.loads(raw)

    # Default empty session
    return {
        "session_id": session_id,
        "conversation_history": [],
        "slots": {
            "loan_id": None,
            "complaint_id": None,
            "order_id": None,
        },
        "current_intent": None,
        "context_switched": False,
    }


async def save_session(session_id: str, data: dict) -> None:
    """Persist session data with TTL."""
    settings = get_settings()
    redis = await _get_redis()
    serialised = json.dumps(data)
    key = f"session:{session_id}"

    if redis:
        await redis.setex(key, settings.session_ttl, serialised)
        await redis.aclose()
    else:
        _memory_store[key] = serialised


async def delete_session(session_id: str) -> None:
    """Clear session (e.g., after escalation or explicit reset)."""
    redis = await _get_redis()
    key = f"session:{session_id}"

    if redis:
        await redis.delete(key)
        await redis.aclose()
    else:
        _memory_store.pop(key, None)
