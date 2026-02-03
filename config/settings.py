from __future__ import annotations

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    anthropic_api_key: str = ""
    claude_model: str = "claude-sonnet-4-5-20250514"
    chromadb_path: str = "data/chromadb"
    embedding_model: str = "all-mpnet-base-v2"
    knowledge_base_path: str = "data/knowledge_base"
    log_level: str = "INFO"

    # Retrieval settings
    top_k: int = 8
    distance_threshold: float = 1.5

    # Safety thresholds
    min_citation_coverage: float = 0.95
    max_hallucination_rate: float = 0.05

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


def get_settings() -> Settings:
    return Settings()
