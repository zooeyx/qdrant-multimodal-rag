# qdrant-multimodal-rag

Multimodal RAG playground with measurable search-quality. Ingests images and PDFs, runs hybrid retrieval (BGE-M3 dense + sparse, SigLIP 2 image) over a single Qdrant collection with three named vectors per point, reranks with Cohere `rerank-v4.0-pro`, and ships an eval harness so every quality lever is testable instead of vibes-based.

## Stack

- **Backend** — FastAPI, Qdrant client, FlagEmbedding (BGE-M3), transformers (SigLIP 2), Cohere
- **Frontend** — Vite, React 19, TypeScript, Tailwind v4, TanStack Query
- **Vector DB** — Qdrant in Docker
- **Reranker** — Cohere `rerank-v4.0-pro` (32k context)

## Setup

```bash
# 1. Qdrant (dashboard at http://localhost:6333/dashboard)
docker compose up -d

# 2. Backend
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"           # [dev] extra adds pytest + eval harness deps
cp ../.env.example ../.env        # then edit COHERE_API_KEY
uvicorn app.main:app --reload --port 8000

# 3. Frontend (new terminal)
cd frontend
npm install
npm run dev                       # http://localhost:5173
```

First backend startup downloads BGE-M3 (~2GB) and SigLIP 2 base (~400MB). Models warm in `lifespan` so the first request isn't slow.

### Seed the eval corpus

A 10-PDF + 10-image public corpus (arXiv abstracts, Pexels images) is checked in at `backend/data/seed_cache/`. To ingest it through the real upload pipeline:

```bash
cd backend
python scripts/seed.py            # idempotent — sha256 dedupe in /media/upload
```

## API surface

| Method | Path                      | What                                          |
|--------|---------------------------|-----------------------------------------------|
| POST   | `/media/upload`           | Multipart file; auto-detects image vs PDF     |
| GET    | `/media`                  | List points (paginated, optional tag filter)  |
| GET    | `/media/{id}/raw`         | Serve original file                           |
| GET    | `/media/{id}/thumb`       | 256px webp thumbnail                          |
| POST   | `/search/text`            | Hybrid text + optional cross-modal + rerank   |
| POST   | `/search/image`           | Image-similarity search with MMR              |
| PATCH  | `/tags/{id}`              | Replace tag list                              |

`/search/text` body:
```json
{
  "query": "transformer attention",
  "cross_modal": true,
  "tags": null,
  "limit": 10,
  "exact": false,
  "fusion": "rrf"
}
```
- `exact: true` — bypass HNSW (ground-truth recall for eval)
- `fusion: "rrf" | "dbsf"` — rank-fusion vs distribution-based score fusion

Quick curl:
```bash
curl -F "file=@cat.jpg" http://localhost:8000/media/upload
curl -X POST http://localhost:8000/search/text \
  -H "content-type: application/json" \
  -d '{"query":"cat on a couch","cross_modal":true,"limit":10}'
```

## Architecture

One Qdrant collection `media` with named vectors:

| Vector         | Source            | Dim   | Used for                       |
|----------------|-------------------|-------|--------------------------------|
| `text_dense`   | BGE-M3            | 1024  | Semantic text search           |
| `text_sparse`  | BGE-M3 lex_weights| —     | Keyword / lexical match        |
| `image_dense`  | SigLIP 2 base     | 768   | Image + cross-modal text→image |

Search flow (text query):
1. Encode query — BGE-M3 dense + sparse, optionally SigLIP text encoder
2. Qdrant `query_points` with `prefetch=[…]` + `FusionQuery(fusion=Fusion.RRF)`
3. Cohere `rerank-v4.0-pro` against `filename + text + tags` payload docs
4. Return top N

Image-uploads skip rerank (Cohere is text-only) and use Qdrant's native MMR for diversity.

## Evaluation

A 30-query labeled set (10 text, 10 cross-modal text→image, 10 image→image) lives at `backend/tests/eval/queries.json`. Run with the backend up and the seed corpus ingested:

```bash
cd backend
pytest -m eval -s tests/eval/test_search_quality.py
```

The harness prints three tables side-by-side: baseline (HNSW + RRF), exact (no HNSW + RRF), and DBSF (HNSW + DBSF fusion). It computes `recall@10`, `MRR`, `nDCG@10` aggregated and per-modality. It never asserts — it's a measurement, not a gate.

Results on the seed corpus (10 PDFs, ~484 chunks, 9 images):

| config                           | text mrr | cross mrr | image mrr | overall recall@10 |
|----------------------------------|----------|-----------|-----------|-------------------|
| baseline (HNSW + RRF)            | 0.950    | 0.944     | 1.000     | 1.000             |
| exact (no HNSW + RRF)            | 0.950    | 0.944     | 1.000     | 1.000             |
| **DBSF** (HNSW + DBSF fusion)    | 0.950    | **0.722** | 1.000     | **0.929**         |

Two findings:
1. **HNSW approximation is free at this scale** — exact and approximate score identically. Tuning (`m=32`, `ef_construct=256`, `hnsw_ef=256`) is insurance for when the corpus grows.
2. **DBSF hurts cross-modal** — RRF stays the default. SigLIP-2's image-similarity scores live on a different distribution than BGE-M3's dense+sparse scores, and DBSF's z-score normalization amplifies the misalignment instead of smoothing it.

## Layout

```
backend/app/
├── main.py             # FastAPI + lifespan + CORS
├── config.py           # pydantic-settings
├── qdrant_setup.py     # idempotent collection + indexes
├── embedders/
│   ├── text.py         # BGE-M3 singleton
│   ├── image.py        # SigLIP 2 singleton (with 64-token padding fix)
│   └── pdf.py          # pymupdf page extraction
├── ingest.py           # image + pdf pipelines
├── search.py           # hybrid + image + rerank
└── routes.py           # all HTTP endpoints
frontend/src/
├── main.tsx            # mount + QueryClient + Tailwind
├── App.tsx             # tabbed shell (Library | Upload | Search)
├── api.ts              # typed fetch wrappers
└── components/{Upload,SearchBar,ResultsGrid}.tsx
```

## Why these choices

- **BGE-M3** gives dense + sparse + ColBERT in one forward pass (we use the first two; ColBERT is a phase-2 hook).
- **SigLIP 2 base** trades the so400m's accuracy for ~400MB instead of 3GB — swap by changing `IMAGE_MODEL` and `IMAGE_DIM` in `.env`.
- **Cohere rerank-v4.0-pro** has 32k context (vs v3.5's 4k), so PDF page chunks fit without truncation.
- **Native Qdrant MMR** (1.15+) avoids client-side post-processing.
- **RRF over DBSF** for hybrid fusion — measured on the eval set; see Evaluation table.
- **Hand-rolled recursive chunker** (`backend/app/embedders/chunker.py`) splits PDF text into ≤512-token windows with 64-token overlap on paragraph→sentence→word boundaries, using the BGE-M3 tokenizer for accurate counts.
- **`group_by="parent_id"`** in `query_points_groups` collapses multi-chunk hits so top-K results are distinct documents, not four chunks of one PDF.

## Corpus credits

`backend/data/seed_cache/` ships a small public corpus for reproducibility:
- **PDFs** — arXiv preprints (Attention Is All You Need, BERT, RAG, CLIP, ViT, LoRA, Llama 2, BGE-M3, SigLIP, ColBERT). Each is © its authors, redistributed under arXiv's non-exclusive license / CC-BY where applicable.
- **Images** — [Pexels](https://www.pexels.com/), free-use license.
