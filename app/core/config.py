from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "A1 Agent Platform"
    environment: str = "development"
    log_level: str = "INFO"

    database_url: str = "mysql+pymysql://a1:a1pass@localhost:3306/a1?charset=utf8mb4"
    redis_url: str = "redis://localhost:6379/0"
    qdrant_url: str = "http://localhost:6333"
    qdrant_mode: str = "local"
    qdrant_local_path: str = "./data/qdrant"

    mock_ai: bool = False
    mock_embedding_dim: int = 1024

    chunk_size_chars: int = 800
    chunk_overlap_chars: int = 100
    retrieval_top_k: int = 4
    agent_max_steps: int = 4
    http_allowlist: str = "httpbin.org,example.com"

    deepseek_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-chat"
    llm_timeout_seconds: float = 60.0

    embedding_api_key: str = ""
    embedding_base_url: str = "https://api.siliconflow.cn/v1"
    embedding_model: str = "BAAI/bge-m3"


@lru_cache
def get_settings() -> Settings:
    return Settings()
