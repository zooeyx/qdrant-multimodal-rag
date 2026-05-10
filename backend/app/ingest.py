from __future__ import annotations

import hashlib
import io
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import aiofiles
from PIL import Image
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, SparseVector

from .config import settings
from .embedders.chunker import chunk_text
from .embedders.image import ImageEmbedder
from .embedders.ocr import extract_text as ocr_extract
from .embedders.pdf import extract_pages
from .embedders.text import TextEmbedder

_PARENT_NS = uuid.UUID("3b8f0e72-1b2a-4c2c-9f3e-b0c8c0e1c2d3")
_BATCH = 32


async def _save_upload(stream, suffix: str) -> tuple[str, Path]:
    """Stream-write upload to disk, returning (sha256_hex, path)."""
    h = hashlib.sha256()
    tmp_name = f"{uuid.uuid4().hex}{suffix}"
    tmp_path = settings.upload_dir / tmp_name
    async with aiofiles.open(tmp_path, "wb") as f:
        while chunk := await stream.read(1 << 20):
            h.update(chunk)
            await f.write(chunk)
    digest = h.hexdigest()
    final = settings.upload_dir / f"{digest}{suffix}"
    if final.exists():
        tmp_path.unlink(missing_ok=True)
    else:
        tmp_path.rename(final)
    return digest, final


def _parent_uuid(digest: str) -> str:
    return str(uuid.uuid5(_PARENT_NS, digest))


def _chunk_uuid(digest: str, page: int, chunk_index: int) -> str:
    return str(uuid.uuid5(_PARENT_NS, f"{digest}:{page}:{chunk_index}"))


def _make_thumb(src: Path, dst: Path, max_side: int = 256) -> None:
    img = Image.open(src).convert("RGB")
    img.thumbnail((max_side, max_side))
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst, "WEBP", quality=85)


def _make_thumb_from_bytes(png: bytes, dst: Path, max_side: int = 256) -> None:
    img = Image.open(io.BytesIO(png)).convert("RGB")
    img.thumbnail((max_side, max_side))
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst, "WEBP", quality=85)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


async def ingest_image(
    upload,
    *,
    qdrant: QdrantClient,
    image_embedder: ImageEmbedder,
    text_embedder: TextEmbedder,
) -> dict:
    digest, path = await _save_upload(upload, suffix=Path(upload.filename).suffix.lower() or ".bin")
    point_id = _parent_uuid(digest)
    thumb = settings.thumb_dir / f"{point_id}.webp"
    _make_thumb(path, thumb)

    vectors: dict = {"image_dense": image_embedder.embed_image(path)}

    ocr_text = ocr_extract(path)
    if ocr_text:
        out = text_embedder.embed_corpus([ocr_text])
        vectors["text_dense"] = out.dense[0]
        sparse = out.sparse[0]
        if sparse:
            indices, values = zip(*sparse.items())
            vectors["text_sparse"] = SparseVector(indices=list(indices), values=list(values))

    qdrant.upsert(
        collection_name=settings.collection,
        points=[
            PointStruct(
                id=point_id,
                vector=vectors,
                payload={
                    "type": "image",
                    "filename": upload.filename,
                    "path": str(path),
                    "thumb_path": str(thumb),
                    "parent_id": point_id,
                    "page": None,
                    "text": ocr_text or None,
                    "tags": [],
                    "auto_tags": [],
                    "caption": None,
                    "created_at": _now(),
                },
            )
        ],
    )
    return {"id": point_id, "type": "image", "pages": 1, "ocr_chars": len(ocr_text)}


async def ingest_pdf(
    upload,
    *,
    qdrant: QdrantClient,
    text_embedder: TextEmbedder,
) -> dict:
    digest, path = await _save_upload(upload, suffix=".pdf")
    parent_id = _parent_uuid(digest)
    pages = extract_pages(path)
    if not pages:
        return {"id": parent_id, "type": "pdf", "pages": 0}

    # Thumb = first page render
    thumb = settings.thumb_dir / f"{parent_id}.webp"
    _make_thumb_from_bytes(pages[0].png_bytes, thumb)

    # Only embed pages with non-empty text in v1 (visual path is phase 2).
    # Each page is chunked into ≤512-token windows so BGE-M3 sees focused inputs.
    populated = [p for p in pages if p.text]
    units: list[tuple[int, int, int, str]] = []  # (page, chunk_index, chunk_count, text)
    for p in populated:
        page_chunks = chunk_text(p.text)
        for ci, ct in enumerate(page_chunks):
            units.append((p.index, ci, len(page_chunks), ct))

    points: list[PointStruct] = []
    for batch in _chunks(units, _BATCH):
        vecs = text_embedder.embed_corpus([t for _, _, _, t in batch])
        for (page_idx, chunk_idx, chunk_count, ctext), dense, sparse in zip(batch, vecs.dense, vecs.sparse):
            if not sparse:
                continue
            indices, values = zip(*sparse.items())
            points.append(
                PointStruct(
                    id=_chunk_uuid(digest, page_idx, chunk_idx),
                    vector={
                        "text_dense": dense,
                        "text_sparse": SparseVector(indices=list(indices), values=list(values)),
                    },
                    payload={
                        "type": "pdf_page",
                        "filename": upload.filename,
                        "path": str(path),
                        "thumb_path": str(thumb),
                        "parent_id": parent_id,
                        "page": page_idx,
                        "chunk_index": chunk_idx,
                        "chunk_count": chunk_count,
                        "text": ctext,
                        "tags": [],
                        "auto_tags": [],
                        "caption": None,
                        "created_at": _now(),
                    },
                )
            )

    if points:
        for batch in _chunks(points, _BATCH):
            qdrant.upsert(collection_name=settings.collection, points=list(batch))

    return {"id": parent_id, "type": "pdf", "pages": len(populated), "chunks": len(points)}


def _chunks(seq: list, n: int) -> Iterable[list]:
    for i in range(0, len(seq), n):
        yield seq[i : i + n]
