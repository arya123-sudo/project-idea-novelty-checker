# Novelty Checker — static (GitHub Pages) version

A fully client-side port of the AI-Based Project Idea Novelty Checker for
hosting on GitHub Pages (this `docs/` folder). No backend: the embedding model
runs in the visitor's browser.

## Files
- `index.html` / `app.js` — the page. Loads Transformers.js
  (`@xenova/transformers@2.17.2`) from CDN and runs
  `pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2', {quantized:true})`
  with `pooling:'mean', normalize:true`.
- `dept_data.json` — the 36-project department corpus (title, abstract, year)
  with a precomputed 384-dim embedding per project.

## Embeddings
Precomputed locally with **fastembed (ONNX)** —
`TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")`, the same backend
the production server uses (`Embedder.backend == "sbert-onnx"`), so scores
match the server. Query text is `"{title}. {abstract}"`, vectors are
L2-normalised (cosine = dot product), values rounded to 6 decimals.

Sanity check (fastembed, against the stored rounded embeddings):
"Crop Disease Detection using Deep Learning" + short abstract
"Detects crop diseases from leaf images using deep learning so farmers can
act early." → max similarity 0.9164, **novelty 8.4, Low Novelty**, top match
"Crop Disease Detection using Deep Learning" (server ONNX: 8.7 / 0.9127).

## Scoring parity with the server (app/main.py)
Same novelty formula `round(100*(1-max_similarity),1)` clamped 0–100, same
verdict bands (≥70 Highly Novel; 45–69 Moderately Novel; <45 Low Novelty),
same 0.55 duplicate threshold and explanation wording, same `shared_terms()`
logic and STOPWORDS, same neighbourhood-density definition as
`DeptIndex.density()` in app/indexer.py.

## Differences from the server version (honest scope)
- Department corpus: identical, fully in-browser.
- GitHub: live search via the public GitHub API, embedded and re-ranked
  in-browser, top 3 (bonus; fails soft if rate-limited).
- arXiv / Semantic Scholar / OpenAlex: **not** in this static v1 — they are
  part of the server version.
- The server's evidence-based `gap_analysis()` list is not ported in v1;
  score, verdict, explanation, density and closest matches are.
