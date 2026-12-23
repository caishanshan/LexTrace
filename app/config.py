from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    app_mode: Literal["demo", "real"] = "demo"
    data_dir: Path = Path("data")
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"
    model_device: str = ""
    embed_batch_size: int = Field(default=16, ge=1, le=256)
    demo_threshold: float = Field(default=0.3, ge=0, le=1)
    rerank_threshold: float = Field(default=0.5, ge=0, le=1)
    recall_k: int = Field(default=20, ge=1, le=100)
    top_n: int = Field(default=5, ge=1, le=20)
    max_upload_mb: int = Field(default=10, ge=1, le=100)

    @model_validator(mode="after")
    def check_real_mode(self):
        if self.app_mode == "real" and not self.llm_api_key:
            raise ValueError("real 模式必须设置 LLM_API_KEY")
        if self.top_n > self.recall_k:
            raise ValueError("TOP_N 不能大于 RECALL_K")
        return self
