from contextlib import asynccontextmanager

import cohere
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from qdrant_client import QdrantClient

from .config import settings
from .embedders.image import ImageEmbedder
from .embedders.text import TextEmbedder
from .qdrant_setup import init_collection
from .routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.qdrant = QdrantClient(url=settings.qdrant_url)
    init_collection(app.state.qdrant)
    # Warm models at startup so the first request isn't a 30s wait
    app.state.text = TextEmbedder()
    app.state.image = ImageEmbedder()
    app.state.cohere = cohere.AsyncClientV2(api_key=settings.cohere_api_key)
    try:
        yield
    finally:
        app.state.qdrant.close()


app = FastAPI(title="rag", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}
