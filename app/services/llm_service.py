"""
app/services/llm_service.py
Thin wrapper around OpenAI chat completions with retry logic.
"""
import json
from functools import lru_cache
from tenacity import retry, stop_after_attempt, wait_exponential

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from app.core.config import get_settings


@lru_cache
def get_llm(temperature: float = 0.2) -> ChatOpenAI:
    settings = get_settings()
    return ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        temperature=temperature,
        max_tokens=settings.max_tokens_response,
    )


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
async def call_llm(system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
    """Single call to LLM; retries up to 3x on failure."""
    llm = get_llm(temperature)
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    response = await llm.ainvoke(messages)
    return response.content


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
async def call_llm_json(system_prompt: str, user_prompt: str) -> dict:
    """
    Call LLM expecting a JSON response.
    System prompt MUST instruct the model to return only JSON.
    """
    raw = await call_llm(system_prompt, user_prompt, temperature=0.0)
    # Strip markdown fences if present
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    return json.loads(raw.strip())
