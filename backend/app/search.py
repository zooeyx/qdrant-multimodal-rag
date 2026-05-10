from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import cohere
from qdrant_client import QdrantClient
from qdrant_client.models import (
    FieldCondition,
    Filter,
    Fusion,
    FusionQuery,
    MatchAny,
    Mmr,
    NearestQuery,
    Prefetch,
    SearchParams,
    SparseVector,
)

from .config import settings
from .embedders.image import ImageEmbedder
from .embedders.text import TextEmbedder

_RERANK_DOC_MAX_CHARS = 12000  # ~3k tokens, well under v4.0-pro's 32k window
_PREFETCH_LIMIT = 100


def _tag_filter(tags: list[str] | None, type_: str | None = None) -> Filter | None:
    must: list[FieldCondition] = []
    if tags:
        must.append(FieldCondition(key="tags", match=MatchAny(any=tags)))
    if type_:
        must.append(FieldCondition(key="type", match=MatchAny(any=[type_])))
    return Filter(must=must) if must else None


def _build_rerank_doc(payload: dict[str, Any]) -> str:
    parts: list[str] = []
    if payload.get("filename"):
        parts.append(payload["filename"])
    if payload.get("text"):
        parts.append(payload["text"])
    if payload.get("caption"):
        parts.append(f"[caption] {payload['caption']}")
    tags = payload.get("tags") or []
    if tags:
        parts.append(f"[tags] {', '.join(tags)}")
    doc = "\n".join(parts)
    return doc[:_RERANK_DOC_MAX_CHARS]


async def hybrid_text_search(
    *,
    query: str,
    cross_modal: bool,
    tags: list[str] | None,
    limit: int,
    qdrant: QdrantClient,
    text_embedder: TextEmbedder,
    image_embedder: ImageEmbedder,
    cohere_client: cohere.AsyncClientV2,
    exact: bool = False,
    fusion: Literal["rrf", "dbsf"] = "rrf",
) -> list[dict[str, Any]]:
    dense_q, sparse_q = text_embedder.embed_query(query)
    indices, values = (list(sparse_q.keys()), list(sparse_q.values())) if sparse_q else ([], [])

    # exact=True bypasses HNSW per-prefetch — used by eval to ground-truth approximate quality.
    # Otherwise, lift hnsw_ef above the default of 128 for better recall on small collections.
    params = SearchParams(exact=True) if exact else SearchParams(hnsw_ef=settings.hnsw_ef)

    prefetch = [
        Prefetch(query=dense_q, using="text_dense", limit=_PREFETCH_LIMIT, params=params),
        Prefetch(
            query=SparseVector(indices=indices, values=values),
            using="text_sparse",
            limit=_PREFETCH_LIMIT,
            params=params,
        ),
    ]
    if cross_modal:
        img_q = image_embedder.embed_text(query)
        prefetch.append(Prefetch(query=img_q, using="image_dense", limit=_PREFETCH_LIMIT, params=params))

    # Group by parent_id so multiple chunks/pages of the same doc don't crowd top-K.
    fusion_mode = Fusion.DBSF if fusion == "dbsf" else Fusion.RRF
    grouped = qdrant.query_points_groups(
        collection_name=settings.collection,
        prefetch=prefetch,
        query=FusionQuery(fusion=fusion_mode),
        group_by="parent_id",
        group_size=2,
        limit=max(20, limit * 2),  # number of groups
        query_filter=_tag_filter(tags),
        with_payload=True,
    )
    candidates = [hit for g in grouped.groups for hit in g.hits]
    if not candidates:
        return []

    docs = [_build_rerank_doc(p.payload or {}) for p in candidates]
    rerank = await cohere_client.rerank(
        query=query,
        documents=docs,
        model=settings.rerank_model,
        top_n=min(len(candidates), max(limit * 2, 20)),  # over-fetch so dedupe still yields `limit`
    )

    seen: set[str] = set()
    results: list[dict[str, Any]] = []
    for r in rerank.results:
        c = candidates[r.index]
        pid = (c.payload or {}).get("parent_id") or str(c.id)
        if pid in seen:
            continue
        seen.add(pid)
        results.append(
            {
                "id": str(c.id),
                "score": r.relevance_score,
                "fusion_score": c.score,
                "payload": c.payload,
            }
        )
        if len(results) >= limit:
            break
    return results


def image_search(
    *,
    image_path: str | Path,
    tags: list[str] | None,
    limit: int,
    qdrant: QdrantClient,
    image_embedder: ImageEmbedder,
) -> list[dict[str, Any]]:
    vec = image_embedder.embed_image(image_path)
    points = qdrant.query_points(
        collection_name=settings.collection,
        query=NearestQuery(
            nearest=vec,
            mmr=Mmr(diversity=0.4, candidates_limit=max(100, limit * 5)),
        ),
        using="image_dense",
        limit=limit,
        query_filter=_tag_filter(tags, type_="image"),
        with_payload=True,
    ).points
    return [
        {"id": str(p.id), "score": p.score, "fusion_score": None, "payload": p.payload}
        for p in points
    ]
