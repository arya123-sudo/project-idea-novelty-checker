---
title: Novelty Checker v2
emoji: 🔍
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
license: mit
---

# Project Idea Novelty Checker — v2 (Hybrid Engine)

BGE-M3 embeddings + BM25 keyword search + FAISS + Reciprocal Rank Fusion +
BGE cross-encoder reranking, with 5-dimension novelty analysis
(Problem / Method / Technology / Features / Contribution) over a self-built
100-idea dataset plus live OpenAlex, Semantic Scholar, Crossref, arXiv and
GitHub results.

Part of the "AI-Based Project Idea Novelty Checker" mini-project
(Acharya Institute of Technology, Dept. of AI & ML).
The score is an estimated novelty indicator from retrieved evidence —
not a certificate of originality.
