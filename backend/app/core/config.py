from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "ai-customer-service"
    app_env: str = "dev"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # DeepSeek (OpenAI 兼容)
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_chat_model: str = "deepseek-chat"
    deepseek_embedding_model: str = "deepseek-embedding"

    # Spark chat
    spark_app_id: str = ""
    spark_api_key: str = ""
    spark_api_secret: str = ""
    spark_api_url: str = "wss://spark-api.xf-yun.com/v4.0/chat"
    spark_domain: str = "4.0Ultra"

    # Spark embeddings
    spark_embeddingp_url: str = ""
    spark_embeddingq_url: str = ""

    # Chroma
    chroma_persist_dir: str = "./chroma_db"
    chroma_collection_name: str = "customer_service_kb"
    rag_top_k: int = 4


settings = Settings()

