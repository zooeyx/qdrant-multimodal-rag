"""Search-quality eval — prints recall@10, MRR, nDCG@10 aggregated and per-modality.

This is a measurement, not a gate: it never asserts. Run with:
    pytest -m eval -s tests/eval/test_search_quality.py

Requires: backend running at $RAG_BACKEND (default http://localhost:8000) with
the seed corpus already ingested (see scripts/seed.py).
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import httpx
import pytest

K = 10
QUERIES_PATH = Path(__file__).parent / "queries.json"
SEED_DIR = Path(__file__).parent.parent.parent / "data" / "seed_cache"

pytestmark = pytest.mark.eval


# ─── metrics ──────────────────────────────────────────────────────────────

def recall_at_k(retrieved: list[str], relevant: set[str], k: int = K) -> float:
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for i, r in enumerate(retrieved, 1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int = K) -> float:
    dcg = sum((1.0 if r in relevant else 0.0) / math.log2(i + 1) for i, r in enumerate(retrieved[:k], 1))
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


# ─── helpers ──────────────────────────────────────────────────────────────

async def _filename_to_parent_id(client: httpx.AsyncClient) -> dict[str, str]:
    """Walk /media (paginated) building filename → parent_id index."""
    out: dict[str, str] = {}
    offset: str | None = None
    while True:
        params = {"limit": 200, **({"offset": offset} if offset else {})}
        r = await client.get("/media", params=params)
        r.raise_for_status()
        body = r.json()
        for item in body["items"]:
            payload = item.get("payload") or {}
            fname = payload.get("filename")
            pid = payload.get("parent_id")
            if fname and pid and fname not in out:
                out[fname] = pid
        offset = body.get("next_offset")
        if not offset:
            break
    return out


async def _run_one(client: httpx.AsyncClient, q: dict[str, Any], **kwargs) -> list[str]:
    """Hit the right endpoint, return list of parent_ids for top results."""
    if q["modality"] == "image":
        path = SEED_DIR / q["query_image"]
        with path.open("rb") as f:
            r = await client.post(
                "/search/image",
                files={"file": (path.name, f, "image/jpeg")},
                data={"limit": str(K)},
            )
    else:
        body = {"query": q["query"], "limit": K, "cross_modal": q["modality"] == "cross"}
        body.update(kwargs)  # exact, fusion, etc.
        r = await client.post("/search/text", json=body)
    r.raise_for_status()
    return [(res["payload"] or {}).get("parent_id", res["id"]) for res in r.json()["results"]]


def _aggregate(rows: list[tuple[str, list[str], set[str]]]) -> dict[str, float]:
    if not rows:
        return {"recall@10": 0.0, "mrr": 0.0, "ndcg@10": 0.0, "n": 0}
    return {
        "recall@10": sum(recall_at_k(r, exp) for _, r, exp in rows) / len(rows),
        "mrr":       sum(reciprocal_rank(r, exp) for _, r, exp in rows) / len(rows),
        "ndcg@10":   sum(ndcg_at_k(r, exp) for _, r, exp in rows) / len(rows),
        "n": len(rows),
    }


def _print_table(label: str, modality_metrics: dict[str, dict[str, float]]) -> None:
    print(f"\n=== {label} ===")
    print(f"{'modality':<10} {'n':>3} {'recall@10':>10} {'mrr':>8} {'ndcg@10':>9}")
    for mod, m in modality_metrics.items():
        print(f"{mod:<10} {m['n']:>3} {m['recall@10']:>10.3f} {m['mrr']:>8.3f} {m['ndcg@10']:>9.3f}")


async def _run_suite(client: httpx.AsyncClient, fname_to_pid: dict[str, str], **search_kwargs) -> dict[str, dict[str, float]]:
    queries: list[dict[str, Any]] = json.loads(QUERIES_PATH.read_text())
    by_modality: dict[str, list[tuple[str, list[str], set[str]]]] = defaultdict(list)
    missing: list[str] = []

    for q in queries:
        expected = {fname_to_pid.get(f) for f in q["expected_filenames"]}
        expected.discard(None)
        if not expected:
            missing.extend(q["expected_filenames"])
            continue
        retrieved = await _run_one(client, q, **search_kwargs)
        label = q.get("query") or q.get("query_image") or "?"
        by_modality[q["modality"]].append((label, retrieved, expected))

    if missing:
        print(f"  ! {len(missing)} expected files not yet in collection (e.g. {sorted(set(missing))[:3]}). Run scripts/seed.py.")

    metrics = {mod: _aggregate(rows) for mod, rows in by_modality.items()}
    metrics["ALL"] = _aggregate([row for rows in by_modality.values() for row in rows])
    return metrics


# ─── tests ────────────────────────────────────────────────────────────────

async def test_baseline(client: httpx.AsyncClient) -> None:
    fname_to_pid = await _filename_to_parent_id(client)
    metrics = await _run_suite(client, fname_to_pid)
    _print_table("baseline (HNSW approximate, RRF)", metrics)


async def test_exact_search(client: httpx.AsyncClient) -> None:
    """Phase 2: exact=True bypasses HNSW. Gap vs baseline = HNSW approximation cost."""
    fname_to_pid = await _filename_to_parent_id(client)
    metrics = await _run_suite(client, fname_to_pid, exact=True)
    _print_table("exact (no HNSW, RRF)", metrics)


async def test_dbsf_fusion(client: httpx.AsyncClient) -> None:
    """Phase 6: DBSF normalizes score distributions before fusion. Compare to RRF baseline."""
    fname_to_pid = await _filename_to_parent_id(client)
    metrics = await _run_suite(client, fname_to_pid, fusion="dbsf")
    _print_table("DBSF (HNSW approximate)", metrics)
