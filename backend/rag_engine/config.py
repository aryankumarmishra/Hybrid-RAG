from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    data_dir: Path = Path("runtime")
    demo_dir: Path = Path("data/demo")
    report_dir: Path = Path("reports")
    static_dir: Path = Path("frontend/dist")
    seed_demo: bool = True
    public_demo: bool = True
    admin_key: SecretStr = SecretStr("")
    cors_origins: list[str] = []
    qdrant_url: str = ""
    qdrant_api_key: SecretStr = SecretStr("")
    collection: str = "rag_main"
    device: Literal["auto", "cpu", "cuda"] = "cpu"
    model_threads: int = Field(2, ge=1, le=16)
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embed_revision: str = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    rerank_revision: str = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
    batch_size: int = Field(24, ge=1, le=256)
    chunk_words: int = Field(150, ge=4, le=250)
    chunk_overlap: int = Field(25, ge=0, le=100)
    max_upload_bytes: int = Field(8 * 1024 * 1024, gt=0)
    max_extracted_chars: int = Field(1_000_000, gt=0)
    max_chunks: int = Field(12_000, gt=0)
    max_documents: int = Field(5000, gt=0)
    max_cache_entries: int = Field(24_000, ge=0)
    max_top_k: int = Field(12, ge=1, le=40)
    candidates: int = Field(24, ge=1, le=100)
    rerank_min_score: float = -8.0
    rate_per_minute: int = Field(40, gt=0)
    max_inflight: int = Field(2, ge=1, le=8)
    queue_limit: int = Field(4, ge=1, le=40)
    timeout: float = Field(35, gt=0, le=180)
    max_output_tokens: int = Field(450, ge=80, le=2000)
    provider: Literal["extractive", "ollama", "openai"] = "extractive"
    llm_url: str = ""
    llm_model: str = ""
    llm_api_key: SecretStr = SecretStr("")
    judge_provider: Literal["disabled", "ollama", "openai"] = "disabled"
    judge_url: str = ""
    judge_model: str = ""
    judge_api_key: SecretStr = SecretStr("")
    judge_embedding_model: str = ""

    @model_validator(mode="after")
    def validate_limits(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_words:
            raise ValueError("chunk_overlap must be smaller than chunk_words")
        if not self.public_demo and len(self.admin_key.get_secret_value()) < 20:
            raise ValueError("private mode requires an admin key with at least 20 characters")
        if self.provider != "extractive" and not (self.llm_url and self.llm_model):
            raise ValueError("set RAG_LLM_URL and RAG_LLM_MODEL for generative providers")
        if self.judge_provider != "disabled" and not (
            self.judge_url and self.judge_model and self.judge_embedding_model
        ):
            raise ValueError("configure the judge URL, chat model and embedding model")
        return self
