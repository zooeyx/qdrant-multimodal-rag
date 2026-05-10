from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    cohere_api_key: str

    qdrant_url: str = "http://localhost:6333"
    collection: str = "media"

    text_model: str = "BAAI/bge-m3"
    image_model: str = "google/siglip2-base-patch16-256"
    text_dim: int = 1024
    image_dim: int = 768

    upload_dir: Path = Path("./data/uploads")
    thumb_dir: Path = Path("./data/thumbs")

    device: str = "auto"  # auto | cpu | mps | cuda

    rerank_model: str = "rerank-v4.0-pro"

    # HNSW tuning. Defaults aim at high recall (m=32) over a small collection.
    # ef_construct only takes effect on collection create; m can be updated live.
    hnsw_m: int = 32
    hnsw_ef_construct: int = 256
    hnsw_ef: int = 256  # query-time, per-prefetch


settings = Settings()
settings.upload_dir.mkdir(parents=True, exist_ok=True)
settings.thumb_dir.mkdir(parents=True, exist_ok=True)


def resolve_device() -> str:
    if settings.device != "auto":
        return settings.device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
