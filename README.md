# AI-Based Project Idea Novelty Checker

Mini Project — Department of AI & ML, Acharya Institute of Technology, Bengaluru

## 🟢 Live Demo (GitHub Pages — always on)
**https://arya123-sudo.github.io/project-idea-novelty-checker/** — a fully client-side version in `docs/`: the same `all-MiniLM-L6-v2` model runs **in the visitor's browser** (Transformers.js) and checks the idea against **live research papers and GitHub** (OpenAlex, Semantic Scholar, Crossref — including IEEE-venue papers — arXiv, GitHub), with the same scoring, 0.55 duplicate threshold and verdicts as the server. No server, so no sleeping and no free-hours cap. First load downloads the model (~25 MB); checks then run locally in seconds.
*🏫 Department Projects section: both versions check the idea against the department's own past projects in a separate, clearly-labelled section — currently a **36-project sample corpus**, because the department's real project archive has not been supplied yet. When the archive is provided, only the data file changes and the section checks against the real record. The headline novelty score is computed from live research papers + GitHub.*

## 🟡 Server version (Render — suspended until January reset)
**https://project-idea-novelty-checker.onrender.com** — full FastAPI version (ONNX SBERT backend + live arXiv, GitHub, Semantic Scholar and OpenAlex + the 36-project sample corpus). It recovered on 1 Dec 2026 after the November free-tier suspension, then **suspended again on 18 Dec 2026** when the December free-hours cap (750 instance-hours/month) was hit; it resumes automatically at the January reset. The Pages version above is the always-on demo meanwhile.

**Team:** Arya R Yaligar (1AY24AI012) · Bhargav Raj (1AY24AI019) · D Bargav (1AY24AI028) · G Vajresh Shenoy (1AY24AI034)
**Guide:** Mr. Praveen Arokiaraj, Assistant Professor, Dept. of AI & ML

## Also in this repo (built 6 Dec 2026)

### `own-model-track/` — our own dataset + our own trained model
Built on the guide's feedback that a resume-worthy project needs a self-made dataset and a self-trained model, not only APIs and ready datasets. The original prototype above is untouched.
- **Own dataset:** 100 project ideas created by the team (36 seed + 64 brainstormed, source-labelled) + 150 labelled similar/different pairs (75/75, including 45 hand-written paraphrases).
- **Own model:** `all-MiniLM-L6-v2` fine-tuned by the team on those pairs (contrastive cosine-similarity loss, 4 epochs, final train loss 0.046). It is a fine-tuned language model (Sentence-BERT encoder) — not an LLM built from scratch, and it is not claimed as one.
- **Result:** on all 150 pairs, the fine-tuned model widened the similar-vs-different separation gap from 0.573 → 0.767 (+34%) and the class safety margin 0.146 → 0.333 (2.3×) over the pretrained model. See `own-model-track/RESULTS.md` and `MODEL_CARD.md` (the 87 MB weights file is not on GitHub due to size limits; it is available on request).
- A standalone demo (`own-model-track/demo/`) runs the fine-tuned model over the 100-idea dataset — verified: a face-recognition attendance duplicate scores **Novelty 9.2 (Low Novelty)**, top match 90.8%.

### `prototype-v2/` — hybrid-retrieval upgrade (experimental)
A second-generation engine: **BGE-M3 embeddings + BM25 + FAISS → Reciprocal Rank Fusion → BGE cross-encoder reranking → 5-dimension comparison** (Problem / Method / Technology / Features / Contribution) producing an estimated novelty indicator, over the team's own 100-idea dataset + live OpenAlex / Semantic Scholar / Crossref / arXiv / GitHub.
- **Verified locally in a real browser:** attendance duplicate → **Novelty 38/100 (Low Novelty)**, closest match the dataset's face-recognition attendance project, dimensions Problem 79% / Method 36% / Technology 67% / Features 61% / Contribution 75%.
- **Hosting status (honest):** the models total ~3.4 GB and need a GPU, which no free tier offers reliably. A free Hugging Face ZeroGPU Space exists (https://huggingface.co/spaces/Aryayaliga1212/novelty-checker-v2) but free ZeroGPU quota is only a few minutes a day, so it is a limited demo link, not an always-on one. v2 runs dependably on a laptop.
- **Decision rule:** v1 (above) remains the main version; v2 is adopted only if it proves itself in regular use.

## Problem
Project ideas are often rejected late as "already done". Students cannot easily check past department projects, arXiv papers and GitHub repos, and keyword search misses reworded / paraphrased versions of the same idea. Late rejection wastes weeks.

## What this does (v1)
Enter a new project **title + abstract**. The system:
1. Embeds it with Sentence-Transformers (`all-MiniLM-L6-v2`)
2. Searches a **FAISS** index of past department projects + live **arXiv** and **GitHub** results
3. Returns a **Novelty Score (0–100)**, a verdict, and the **closest matches** with cosine similarity — so a student/faculty can see *why* an idea looks novel or duplicate, early.
4. Adds a **topic-crowdedness reading** (neighbourhood density over the department corpus, after Wang et al. 2025) and a plain-language **explanation** of the verdict — closest prior work vs the evaluation-derived 0.55 duplicate threshold, plus the shared concepts behind each match.

See `EXPLANATION.md` for the pitch, technique justifications and viva Q&A, and `RESEARCH_PAPERS.md` for the annotated 12-paper literature pack.

Verdicts: `>=70` Highly Novel · `45–69` Moderately Novel — differentiate clearly · `<45` Low Novelty — very similar work exists

## Architecture — v1 (as in synopsis)
```
New Idea (Title + Abstract)
        ↓
Sentence-Transformer Embedding
        ↓
FAISS Search: Dept corpus + arXiv + GitHub
        ↓
Cosine Similarity Score
        ↓
Novelty Verdict + Closest Matches
```
Backend: **FastAPI** · Evaluation: **ROC-AUC, Precision, Recall, F1** on labeled similar/different pairs

## Architecture — own-model track
```
Team creates dataset: 100 ideas + 150 labelled pairs (similar / different)
        ↓
Fine-tune all-MiniLM-L6-v2 on the pairs (contrastive cosine-similarity loss)
        ↓
Trained model embeds the 100-idea dataset → FAISS index
        ↓
New Idea → embedded by OUR trained model → cosine vs dataset
        ↓
Novelty Score + Closest Matches (from our own dataset only)
```
The point of this track: the dataset and the model weights are the team's own work, so the analysis is based on something they built and can explain end-to-end — data creation, pair labelling, training, evaluation.

## Architecture — prototype v2 (hybrid retrieval)
```
New Idea (Title + Abstract)
        ↓
Candidate pool: own 100-idea dataset + live papers (OpenAlex / Semantic Scholar /
Crossref / arXiv) + GitHub
        ↓
Two retrievers in parallel:
  • Dense — BGE-M3 embeddings → FAISS        • Keyword — BM25
        ↓
Reciprocal Rank Fusion (k=60) merges both rankings
        ↓
BGE cross-encoder reranker re-scores the top 12 → top 5
        ↓
5-dimension comparison vs the closest matches:
Problem · Method · Technology · Features · Contribution
        ↓
Estimated Novelty Indicator (0–100) + per-dimension overlap + evidence
```
Backend: **FastAPI** (Gradio front-end for the hosted Space) · History in SQLite/PostgreSQL · Knowledge graph (NetworkX) and trend chart in the full app. Unlike v1, the indicator is **not** `100 − cosine`: it is a weighted blend of the five dimension overlaps, so an idea can share a problem yet differ in method and still score as differentiated.

> Honest fallback: if `sentence-transformers` is not installed, the app automatically falls back to TF-IDF embeddings so the demo still runs offline. Install the full requirements to use SBERT (the synopsis model).

## Run it
```bash
cd novelty-checker
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt        # full: SBERT + FAISS + FastAPI
# light demo only: pip install -r requirements-light.txt
uvicorn app.main:app --reload --port 8000
```
Open http://localhost:8000 — paste a title + abstract and click **Check Novelty**.

API: `POST /api/check`  `{"title": "...", "abstract": "...", "check_external": true}`

## Evaluation
```bash
python evaluation/evaluate.py
```
Uses `data/labeled_pairs.csv` — **60 labeled pairs** (30 similar/paraphrased, 30 different) — and prints ROC-AUC, Precision, Recall, F1 at the operating threshold.

**Measured results (SBERT, threshold 0.55): ROC-AUC 1.000 · Precision 1.000 · Recall 0.933 · F1 0.966**
TF-IDF fallback on the same set: ROC-AUC 0.933 · F1 0.868 — see `REPORT.md` §6 for the full comparison and why SBERT matters for paraphrases.

Live check example — "Crop Disease Detection using Deep Learning" → **Novelty 8.7 (Low Novelty)**, matched against the dept corpus (0.913), GitHub repos (0.822) and arXiv papers (0.807) in one result list.

## Data
- `data/dept_projects.json` — sample department corpus (replace/extend with the real department archive — this is the project's unique corpus no public tool has)
- `data/labeled_pairs.csv` — labeled pairs for evaluation (extend to 60–100 pairs for the final report)

## Structure
```
app/main.py        FastAPI app + /api/check
app/embedder.py    SBERT embedder with TF-IDF fallback
app/indexer.py     FAISS index over the dept corpus
app/external.py    Live arXiv + GitHub search
static/index.html  Web UI (student/faculty)
docs/              GitHub Pages client-side version
own-model-track/   Own dataset + fine-tuned model + its demo (6 Dec 2026)
prototype-v2/      Hybrid BGE-M3/BM25/reranker engine + ZeroGPU Space code
evaluation/        Metrics script
tests/             Smoke tests
```
