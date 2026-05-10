from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    HnswConfigDiff,
    PayloadSchemaType,
    SparseVectorParams,
    VectorParams,
)

from .config import settings


def init_collection(client: QdrantClient) -> None:
    name = settings.collection
    desired = HnswConfigDiff(m=settings.hnsw_m, ef_construct=settings.hnsw_ef_construct)

    if client.collection_exists(name):
        # Idempotent live re-tune: only update if the current config drifts from desired.
        info = client.get_collection(name)
        cur = info.config.hnsw_config
        if cur.m != settings.hnsw_m or cur.ef_construct != settings.hnsw_ef_construct:
            client.update_collection(collection_name=name, hnsw_config=desired)
        return

    client.create_collection(
        collection_name=name,
        vectors_config={
            "text_dense": VectorParams(size=settings.text_dim, distance=Distance.COSINE),
            "image_dense": VectorParams(size=settings.image_dim, distance=Distance.COSINE),
        },
        sparse_vectors_config={
            "text_sparse": SparseVectorParams(),
        },
        hnsw_config=desired,
    )

    for field in ("type", "tags", "filename", "parent_id"):
        client.create_payload_index(name, field_name=field, field_schema=PayloadSchemaType.KEYWORD)
    for field in ("page", "chunk_index"):
        client.create_payload_index(name, field_name=field, field_schema=PayloadSchemaType.INTEGER)
