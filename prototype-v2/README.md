# Prototype v2 — Hybrid Engine (IdeaVault AI 2.0 stack)

A **separate** prototype implementing the updated technology stack. The deployed
v1 prototype and the own-model track are untouched; v2 replaces them only if it
proves better.

## Stack (as built, honestly)
| Layer | Technology | Status |
|---|---|---|
| Frontend | HTML, CSS, JavaScript | ✅ |
| Backend | Python + FastAPI | ✅ |
| Embeddings | **BGE-M3** (dense, FAISS `IndexFlatIP`) | ✅ |
| Keyword search | **BM25** (rank_bm25) | ✅ |
| Rank fusion | **Reciprocal Rank Fusion** (k=60) | ✅ |
| Reranking | **BGE Reranker** (bge-reranker-base cross-encoder) | ✅ |
| Analysis | **5-dimension comparison** — Problem / Method / Technology / Features / Contribution → estimated novelty indicator | ✅ |
| Database | SQLAlchemy — **PostgreSQL** when `DATABASE_URL` is set, SQLite otherwise (same schema) | ✅ |
| Research sources | OpenAlex, Semantic Scholar, Crossref, arXiv | ✅ live, fail-soft |
| Code repositories | GitHub REST API | ✅ live |
| IEEE / Elsevier | Direct APIs need approved institutional keys (not available). IEEE-venue papers still surface via **Crossref/OpenAlex metadata with venue + DOI** (verified: an IEEE ICICACS 2026 paper appears in results). | ⚠️ via metadata |
| LLM | **Gemini API** — used for the explanation only when `GEMINI_API_KEY` is set; otherwise a transparent evidence-based template explanation (labelled in the UI) | ⚠️ key optional |
| Visualizations | Plotly trend chart (papers/year) with a no-CDN fallback | ✅ |
| Knowledge graph | NetworkX graph (idea ↔ matches ↔ shared tech/methods), rendered in the page | ✅ |

## Run
```bash
pip install fastapi uvicorn sentence-transformers faiss-cpu rank_bm25 networkx sqlalchemy requests
python -m app.main        # from this folder; serves http://localhost:8001
```
First start downloads BGE-M3 (~2.3 GB) + reranker (~1.1 GB) and takes ~2 min to load on CPU.
Each check takes ~1–3 min on CPU (live fetching + embedding + reranking).

Optional: `GEMINI_API_KEY=... python -m app.main` enables Gemini explanations.
`DATABASE_URL=postgresql://... python -m app.main` switches history storage to PostgreSQL.

## Verified (6 Dec 2026, real browser)
Attendance duplicate test → **Novelty 38/100, Low Novelty**; closest match
"Smart Attendance System using Face Recognition" (our dataset) with 5-dimension
overlap Problem 79% / Method 36% / Technology 67% / Features 61% / Contribution 75%;
top-5 mixes our dataset + real Crossref/Semantic Scholar papers (with DOIs) + a GitHub repo.
Note the difference from v1's single score: v2 explains *where* the overlap is.
