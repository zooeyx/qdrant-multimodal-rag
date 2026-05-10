"""Download a small public seed corpus and POST it to /media/upload.

Idempotent: the upload endpoint dedupes by sha256, so re-runs are no-ops.
Run with the backend up at http://localhost:8000 and Qdrant at :6333.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import httpx

BACKEND = "http://localhost:8000"
STAGING = Path(__file__).parent.parent / "data" / "seed_cache"

# arXiv abstract PDFs — small, public, diverse.
PDFS: list[tuple[str, str]] = [
    ("attention-is-all-you-need.pdf", "https://arxiv.org/pdf/1706.03762.pdf"),
    ("bert.pdf",                      "https://arxiv.org/pdf/1810.04805.pdf"),
    ("rag.pdf",                       "https://arxiv.org/pdf/2005.11401.pdf"),
    ("clip.pdf",                      "https://arxiv.org/pdf/2103.00020.pdf"),
    ("vit.pdf",                       "https://arxiv.org/pdf/2010.11929.pdf"),
    ("lora.pdf",                      "https://arxiv.org/pdf/2106.09685.pdf"),
    ("llama2.pdf",                    "https://arxiv.org/pdf/2307.09288.pdf"),
    ("bge-m3.pdf",                    "https://arxiv.org/pdf/2402.03216.pdf"),
    ("siglip.pdf",                    "https://arxiv.org/pdf/2303.15343.pdf"),
    ("colbert.pdf",                   "https://arxiv.org/pdf/2004.12832.pdf"),
]

# Free-license CDN images — distinct subjects for cross-modal eval.
# Pexels/cataas don't require auth and accept generic User-Agents.
IMAGES: list[tuple[str, str]] = [
    ("cat.jpg",       "https://images.pexels.com/photos/45201/kitty-cat-kitten-pet-45201.jpeg?auto=compress&cs=tinysrgb&w=640"),
    ("dog.jpg",       "https://images.pexels.com/photos/1108099/pexels-photo-1108099.jpeg?auto=compress&cs=tinysrgb&w=640"),
    ("car.jpg",       "https://images.pexels.com/photos/170811/pexels-photo-170811.jpeg?auto=compress&cs=tinysrgb&w=640"),
    ("sunflower.jpg", "https://images.pexels.com/photos/635522/pexels-photo-635522.jpeg?auto=compress&cs=tinysrgb&w=640"),
    ("mountain.jpg",  "https://images.pexels.com/photos/417173/pexels-photo-417173.jpeg?auto=compress&cs=tinysrgb&w=640"),
    ("eagle.jpg",     "https://images.pexels.com/photos/2317904/pexels-photo-2317904.jpeg?auto=compress&cs=tinysrgb&w=640"),
    ("eiffel.jpg",    "https://images.pexels.com/photos/338515/pexels-photo-338515.jpeg?auto=compress&cs=tinysrgb&w=640"),
    ("sailboat.jpg",  "https://images.pexels.com/photos/1118448/pexels-photo-1118448.jpeg?auto=compress&cs=tinysrgb&w=640"),
    ("pizza.jpg",     "https://images.pexels.com/photos/315755/pexels-photo-315755.jpeg?auto=compress&cs=tinysrgb&w=640"),
    ("bicycle.jpg",   "https://images.pexels.com/photos/100582/pexels-photo-100582.jpeg?auto=compress&cs=tinysrgb&w=640"),
]


_UA = "rag-learning-seed/0.1 (https://github.com/local; user@example.com)"


async def _download(client: httpx.AsyncClient, name: str, url: str) -> Path:
    dst = STAGING / name
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    # Wikimedia rejects requests without a descriptive User-Agent.
    r = await client.get(url, headers={"User-Agent": _UA}, follow_redirects=True, timeout=60)
    r.raise_for_status()
    dst.write_bytes(r.content)
    return dst


async def _upload(client: httpx.AsyncClient, path: Path, mime: str) -> dict:
    with path.open("rb") as f:
        r = await client.post(
            f"{BACKEND}/media/upload",
            files={"file": (path.name, f, mime)},
            timeout=300,  # PDFs trigger BGE-M3 encode; can be slow on cpu/mps
        )
    r.raise_for_status()
    return r.json()


async def main() -> int:
    STAGING.mkdir(parents=True, exist_ok=True)

    async with httpx.AsyncClient() as client:
        try:
            await client.get(f"{BACKEND}/healthz", timeout=5)
        except httpx.RequestError:
            print(f"backend not reachable at {BACKEND} — start it with `uvicorn app.main:app --port 8000`", file=sys.stderr)
            return 1

        # Download in parallel; upload sequentially to keep memory predictable.
        items: list[tuple[Path, str]] = []
        downloads = [_download(client, n, u) for n, u in PDFS] + [_download(client, n, u) for n, u in IMAGES]
        results = await asyncio.gather(*downloads, return_exceptions=True)
        for (name, _), result in zip(PDFS + IMAGES, results):
            if isinstance(result, Exception):
                print(f"  download failed: {name} — {result}", file=sys.stderr)
                continue
            mime = "application/pdf" if name.endswith(".pdf") else "image/jpeg"
            items.append((result, mime))

        for path, mime in items:
            try:
                resp = await _upload(client, path, mime)
                print(f"  uploaded {path.name} → {resp.get('id')} ({resp.get('type')}, {resp.get('pages')}p)")
            except httpx.HTTPStatusError as e:
                print(f"  upload failed: {path.name} — {e.response.status_code} {e.response.text[:200]}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
