# Novelty Checker — static (GitHub Pages) version

A fully client-side port of the AI-Based Project Idea Novelty Checker for
hosting on GitHub Pages (this `docs/` folder). No backend: the embedding model
runs in the visitor's browser.

## Scope of this version (changed 26 Nov 2026, at Arya's direction)
The evidence base is **live research papers + GitHub**, searched from the
browser. The **department corpus is NOT used here** — department-level
checking cannot be claimed without the real department project archive,
which the department has not provided. Department-corpus checking remains
in the server version (`app/` + `data/dept_projects.json`) and activates
when that real archive is supplied. `dept_data.json` is still on disk in
this folder but is no longer fetched or used by the page.

## Live sources (each fails soft independently; top 3 per source kept)
- **OpenAlex** — `api.openalex.org/works?search=…`; abstracts reconstructed
  from `abstract_inverted_index`; venue + DOI/landing-page link shown.
- **Semantic Scholar** — `api.semanticscholar.org/graph/v1/paper/search`.
- **Crossref (incl. IEEE venues)** — `api.crossref.org/works?query.bibliographic=…`.
  IEEE Xplore's own API needs a paid key; Crossref indexes IEEE-venue
  papers, so that is the channel through which they surface. Abstracts are
  often absent in Crossref — title-only candidates are embedded too.
- **arXiv** — `export.arxiv.org/api/query` Atom feed, parsed in-browser;
  wrapped in try/catch and fails silently if the browser blocks it (CORS).
- **GitHub** — public repo search API (can be unchecked in the UI).

All candidates are embedded with the same in-browser MiniLM model and
re-ranked by cosine similarity; the merged list drives the score.

## Files
- `index.html` / `app.js` — the page. Loads Transformers.js
  (`@xenova/transformers@2.17.2`) from CDN and runs
  `pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2', {quantized:true})`
  with `pooling:'mean', normalize:true`.
- `dept_data.json` — legacy precomputed department-corpus embeddings.
  **Unused by this version** (see scope note above); kept on disk only.

## Scoring parity with the server (app/main.py)
Same novelty formula `round(100*(1-max_similarity),1)` clamped 0–100, taken
over ALL matches from every source; same verdict bands (≥70 Highly Novel;
45–69 Moderately Novel; <45 Low Novelty); same 0.55 duplicate threshold and
explanation wording pattern (citing the closest prior work and its source);
same `shared_terms()` logic and STOPWORDS. Query text is
`"{title}. {abstract}"`, vectors L2-normalised (cosine = dot product).

## Differences from the server version (honest scope)
- Sources: server searches its department FAISS corpus + arXiv, GitHub,
  Semantic Scholar and OpenAlex. This page has **no department corpus**;
  it adds Crossref and keeps arXiv / Semantic Scholar / OpenAlex / GitHub
  as live in-browser searches.
- No department density/crowdedness reading here (that needs the corpus).
- The server's evidence-based `gap_analysis()` list is not ported.
- Live-source availability depends on each API and on browser CORS;
  arXiv in particular may be blocked in some browsers and then simply
  contributes no matches.
