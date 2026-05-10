"""Hand-rolled recursive text chunker for BGE-M3.

Splits on paragraph → line → sentence → word, falling back to raw token slicing
only when no structural separator helps. Counts tokens with the actual BGE-M3
tokenizer so windows fit the model's context exactly.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Sequence

_SEPS: tuple[str, ...] = ("\n\n", "\n", ". ", " ")


@lru_cache(maxsize=1)
def _tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("BAAI/bge-m3")


def _count(text: str) -> int:
    return len(_tokenizer().encode(text, add_special_tokens=False))


def _split_recursive(text: str, max_tokens: int, sep_idx: int = 0) -> list[str]:
    """Return pieces each ≤ max_tokens, splitting on progressively finer separators."""
    if _count(text) <= max_tokens:
        return [text] if text.strip() else []
    if sep_idx >= len(_SEPS):
        # Pathological: split by token slice as a last resort.
        tok = _tokenizer()
        ids = tok.encode(text, add_special_tokens=False)
        return [tok.decode(ids[i : i + max_tokens]) for i in range(0, len(ids), max_tokens)]
    parts = text.split(_SEPS[sep_idx])
    if len(parts) == 1:
        return _split_recursive(text, max_tokens, sep_idx + 1)
    out: list[str] = []
    for p in parts:
        if not p.strip():
            continue
        if _count(p) > max_tokens:
            out.extend(_split_recursive(p, max_tokens, sep_idx + 1))
        else:
            out.append(p)
    return out


def _pack(pieces: Sequence[str], max_tokens: int) -> list[str]:
    """Greedy-pack pieces (each ≤ max_tokens) into chunks ≤ max_tokens, joined by space."""
    chunks: list[str] = []
    buf: list[str] = []
    n = 0
    for p in pieces:
        pn = _count(p)
        if buf and n + pn > max_tokens:
            chunks.append(" ".join(buf))
            buf, n = [], 0
        buf.append(p)
        n += pn
    if buf:
        chunks.append(" ".join(buf))
    return chunks


def _add_overlap(chunks: list[str], overlap_tokens: int) -> list[str]:
    if overlap_tokens <= 0 or len(chunks) < 2:
        return chunks
    tok = _tokenizer()
    out = [chunks[0]]
    for prev, curr in zip(chunks, chunks[1:]):
        prev_ids = tok.encode(prev, add_special_tokens=False)
        prefix = tok.decode(prev_ids[-overlap_tokens:]).strip() if prev_ids else ""
        out.append(f"{prefix} {curr}".strip() if prefix else curr)
    return out


def chunk_text(text: str, *, max_tokens: int = 512, overlap_tokens: int = 64) -> list[str]:
    if not text or not text.strip():
        return []
    pieces = _split_recursive(text, max_tokens)
    chunks = _pack(pieces, max_tokens)
    return _add_overlap(chunks, overlap_tokens)
