"""
app/core/config.py
Centralised settings loaded from environment variables / .env file.
"""
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM
    openai_api_key: str = "changeme" # str in production
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    # Vector DB — Pinecone
    pinecone_api_key: str = "changeme" # str in production
    pinecone_index_name: str = "docassist"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # App
    app_env: str = "development" # this will change in production
    log_level: str = "INFO"
    top_k: int = 3
    chunk_size: int = 500
    chunk_overlap: int = 50
    max_tokens_response: int = 1024
    session_ttl: int = 3600


@lru_cache
def get_settings() -> Settings:
    return Settings()
