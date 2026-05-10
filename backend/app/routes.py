from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

import aiofiles
import cohere
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny

from .config import settings
from .embedders.image import ImageEmbedder
from .embedders.text import TextEmbedder
from .ingest import ingest_image, ingest_pdf
from .search import hybrid_text_search, image_search

router = APIRouter()


def _qdrant(request: Request) -> QdrantClient:
    return request.app.state.qdrant


def _text(request: Request) -> TextEmbedder:
    return request.app.state.text


def _image(request: Request) -> ImageEmbedder:
    return request.app.state.image


def _cohere(request: Request) -> cohere.AsyncClientV2:
    return request.app.state.cohere


# ─── media ────────────────────────────────────────────────────────────────

@router.post("/media/upload")
async def upload_media(
    file: UploadFile = File(...),
    qdrant: QdrantClient = Depends(_qdrant),
    text: TextEmbedder = Depends(_text),
    image: ImageEmbedder = Depends(_image),
) -> dict[str, Any]:
    name = (file.filename or "").lower()
    ct = (file.content_type or "").lower()
    if ct.startswith("image/") or name.endswith((".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp")):
        return await ingest_image(file, qdrant=qdrant, image_embedder=image, text_embedder=text)
    if ct == "application/pdf" or name.endswith(".pdf"):
        return await ingest_pdf(file, qdrant=qdrant, text_embedder=text)
    raise HTTPException(415, f"unsupported file type: {ct or name}")


@router.get("/media")
def list_media(
    limit: int = 50,
    offset: str | None = None,
    tag: str | None = None,
    qdrant: QdrantClient = Depends(_qdrant),
) -> dict[str, Any]:
    flt = Filter(must=[FieldCondition(key="tags", match=MatchAny(any=[tag]))]) if tag else None
    points, next_offset = qdrant.scroll(
        collection_name=settings.collection,
        limit=limit,
        offset=offset or None,
        scroll_filter=flt,
        with_payload=True,
        with_vectors=False,
    )
    return {
        "items": [{"id": str(p.id), "payload": p.payload} for p in points],
        "next_offset": str(next_offset) if next_offset else None,
    }


@router.get("/media/{point_id}/raw")
def get_raw(point_id: str, qdrant: QdrantClient = Depends(_qdrant)) -> FileResponse:
    payload = _payload_or_404(qdrant, point_id)
    p = Path(payload["path"])
    if not p.exists():
        raise HTTPException(404, "file missing on disk")
    return FileResponse(p, filename=payload.get("filename") or p.name)


@router.get("/media/{point_id}/thumb")
def get_thumb(point_id: str, qdrant: QdrantClient = Depends(_qdrant)) -> FileResponse:
    payload = _payload_or_404(qdrant, point_id)
    t = Path(payload.get("thumb_path") or "")
    if not t.exists():
        raise HTTPException(404, "thumb missing")
    return FileResponse(t, media_type="image/webp")


def _payload_or_404(qdrant: QdrantClient, point_id: str) -> dict[str, Any]:
    pts = qdrant.retrieve(settings.collection, ids=[point_id], with_payload=True, with_vectors=False)
    if not pts:
        raise HTTPException(404, "not found")
    return pts[0].payload or {}


# ─── search ───────────────────────────────────────────────────────────────

class TextSearchBody(BaseModel):
    query: str
    cross_modal: bool = False
    tags: list[str] | None = None
    limit: int = Field(default=10, ge=1, le=50)
    exact: bool = False
    fusion: Literal["rrf", "dbsf"] = "rrf"


@router.post("/search/text")
async def search_text(
    body: TextSearchBody,
    qdrant: QdrantClient = Depends(_qdrant),
    text: TextEmbedder = Depends(_text),
    image: ImageEmbedder = Depends(_image),
    co: cohere.AsyncClientV2 = Depends(_cohere),
) -> dict[str, Any]:
    results = await hybrid_text_search(
        query=body.query,
        cross_modal=body.cross_modal,
        tags=body.tags,
        limit=body.limit,
        qdrant=qdrant,
        text_embedder=text,
        image_embedder=image,
        cohere_client=co,
        exact=body.exact,
        fusion=body.fusion,
    )
    return {"results": results}


@router.post("/search/image")
async def search_image(
    file: UploadFile = File(...),
    tags: Annotated[str | None, Form()] = None,
    limit: Annotated[int, Form()] = 20,
    qdrant: QdrantClient = Depends(_qdrant),
    image: ImageEmbedder = Depends(_image),
) -> dict[str, Any]:
    suffix = Path(file.filename or "query.bin").suffix.lower() or ".bin"
    tmp = settings.upload_dir / f"_query_{Path(file.filename or 'q').stem}{suffix}"
    async with aiofiles.open(tmp, "wb") as f:
        while chunk := await file.read(1 << 20):
            await f.write(chunk)
    try:
        tag_list = [t.strip() for t in tags.split(",")] if tags else None
        results = image_search(
            image_path=tmp,
            tags=tag_list,
            limit=limit,
            qdrant=qdrant,
            image_embedder=image,
        )
    finally:
        tmp.unlink(missing_ok=True)
    return {"results": results}


# ─── tags ─────────────────────────────────────────────────────────────────

class TagBody(BaseModel):
    tags: list[str]


@router.patch("/tags/{point_id}")
def set_tags(
    point_id: str,
    body: TagBody,
    qdrant: QdrantClient = Depends(_qdrant),
) -> dict[str, Any]:
    _payload_or_404(qdrant, point_id)
    qdrant.set_payload(
        collection_name=settings.collection,
        payload={"tags": body.tags},
        points=[point_id],
    )
    return {"id": point_id, "tags": body.tags}
