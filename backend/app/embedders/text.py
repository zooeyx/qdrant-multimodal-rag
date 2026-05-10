from dataclasses import dataclass
from typing import Sequence

import numpy as np
from FlagEmbedding import BGEM3FlagModel

from ..config import resolve_device, settings


@dataclass
class TextVectors:
    dense: list[list[float]]
    sparse: list[dict[int, float]]  # token_id -> weight


class TextEmbedder:
    def __init__(self) -> None:
        device = resolve_device()
        # FlagEmbedding's devices arg accepts cuda/cpu reliably; mps support is partial,
        # so coerce to cpu when mps to avoid silent CPU fallback that prints warnings.
        flag_device = device if device in ("cuda", "cpu") else "cpu"
        self.model = BGEM3FlagModel(
            settings.text_model,
            devices=flag_device,
            use_fp16=(flag_device == "cuda"),
        )

    def _encode(self, texts: Sequence[str], is_query: bool) -> TextVectors:
        fn = self.model.encode_queries if is_query else self.model.encode_corpus
        out = fn(
            list(texts),
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        dense = [np.asarray(v, dtype=np.float32).tolist() for v in out["dense_vecs"]]
        # lexical_weights: list[dict[str|int, float]] — coerce keys to int for Qdrant SparseVector
        sparse = [{int(k): float(v) for k, v in lw.items()} for lw in out["lexical_weights"]]
        return TextVectors(dense=dense, sparse=sparse)

    def embed_query(self, text: str) -> tuple[list[float], dict[int, float]]:
        out = self._encode([text], is_query=True)
        return out.dense[0], out.sparse[0]

    def embed_corpus(self, texts: Sequence[str]) -> TextVectors:
        return self._encode(texts, is_query=False)
