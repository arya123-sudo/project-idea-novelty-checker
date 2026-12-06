"""Prototype v2 hybrid engine (IdeaVault AI 2.0 design).

Pipeline: BGE-M3 dense search (FAISS) + BM25 keyword search
  -> Reciprocal Rank Fusion -> BGE cross-encoder reranking
  -> 5-dimension comparison -> estimated novelty indicator.
Corpus: the team's own 100-idea dataset + live multi-source results.
"""
import csv
import math
import os
import re
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

import aspects, sources

BASE = Path(__file__).resolve().parent
RRF_K = 60
TOP_RERANK = 12
TOP_RESULTS = 5


def _tok(text):
    return re.findall(r"[a-z0-9]+", (text or "").lower())


class Engine:
    def __init__(self, device=None):
        from sentence_transformers import SentenceTransformer, CrossEncoder
        print("Loading BGE-M3 ...")
        self.embedder = SentenceTransformer("BAAI/bge-m3", device=device)
        self.embedder.max_seq_length = 1024
        print("Loading BGE reranker ...")
        self.reranker = CrossEncoder("BAAI/bge-reranker-base", device=device)
        self.docs = []          # corpus docs
        self.texts = []         # "title. abstract"
        with open(BASE / "data" / "ideas_dataset.csv", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                self.docs.append({"title": row["title"], "abstract": row["abstract"],
                                  "year": row.get("year") or None,
                                  "source": "Our Dataset", "venue": row.get("domain", ""),
                                  "url": ""})
        self.texts = [f"{d['title']}. {d['abstract']}" for d in self.docs]
        emb = self._embed(self.texts)
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)
        self.bm25 = BM25Okapi([_tok(t) for t in self.texts])
        self._sim_cache = {}
        print(f"Engine ready: {len(self.docs)} corpus ideas indexed.")

    def _embed(self, texts):
        v = self.embedder.encode(texts, normalize_embeddings=True,
                                 show_progress_bar=False, batch_size=32)
        return np.asarray(v, dtype="float32")

    def to(self, device):
        """Move both models to a device (used by the ZeroGPU Space: models rest
        on CPU and move to the GPU only inside the @spaces.GPU call)."""
        try:
            self.embedder.to(device)
        except Exception as e:
            print(f"embedder move to {device} failed: {e}")
        try:
            self.reranker.to(device)
        except Exception as e:
            print(f"reranker move to {device} failed: {e}")

    def embed_sim(self, a, b):
        key = (a, b)
        if key not in self._sim_cache:
            va, vb = self._embed([a, b])
            self._sim_cache[key] = float(va @ vb.T)
            if len(self._sim_cache) > 4000:
                self._sim_cache.clear()
        return self._sim_cache[key]

    # ---------- retrieval ----------
    def _dense_ranks(self, query_text, docs_texts, precomputed=None):
        q = self._embed([query_text])
        if precomputed is not None:
            sims = (precomputed @ q.T).ravel()
        else:
            sims = (self._embed(docs_texts) @ q.T).ravel()
        order = np.argsort(-sims)
        return {int(i): r + 1 for r, i in enumerate(order)}, sims

    def check(self, title, abstract, live_docs=None, src_ok=None, src_failed=None):
        query_text = f"{title}. {abstract}"
        if live_docs is None:
            live_docs, src_ok, src_failed = sources.fetch_all(title)
        all_docs = self.docs + live_docs
        all_texts = self.texts + [f"{d['title']}. {d['abstract']}" for d in live_docs]

        # BM25 over the combined pool (small pool -> per-query is fine)
        bm25 = BM25Okapi([_tok(t) for t in all_texts])
        bscores = bm25.get_scores(_tok(query_text))
        bm25_rank = {int(i): r + 1 for r, i in enumerate(np.argsort(-bscores))}

        # Dense: corpus from the FAISS index, live docs embedded on the fly
        q = self._embed([query_text])
        sims_corpus, idx_corpus = self.index.search(q, len(self.docs))
        all_sims = np.zeros(len(all_docs), dtype="float32")
        for r, i in enumerate(idx_corpus[0]):
            all_sims[int(i)] = float(sims_corpus[0][r])
        if live_docs:
            live_emb = self._embed(all_texts[len(self.docs):])
            all_sims[len(self.docs):] = (live_emb @ q.T).ravel()
        dense_rank = {int(i): r + 1 for r, i in enumerate(np.argsort(-all_sims))}
        dense_sim = {i: float(all_sims[i]) for i in range(len(all_docs))}

        # Reciprocal Rank Fusion
        fused = {}
        for doc_id in range(len(all_docs)):
            fused[doc_id] = (1.0 / (RRF_K + bm25_rank[doc_id]) +
                             1.0 / (RRF_K + dense_rank[doc_id]))
        candidates = sorted(fused, key=lambda i: -fused[i])[:TOP_RERANK]

        # Cross-encoder reranking
        pairs = [(query_text, all_texts[i]) for i in candidates]
        ce_scores = self.reranker.predict(pairs, show_progress_bar=False)
        ranked = sorted(zip(candidates, ce_scores), key=lambda x: -float(x[1]))

        q_asp = aspects.extract_aspects(title, abstract)
        # Batch every text the 5-dimension comparison needs into ONE encode
        # call (was ~15 separate 2-text encodes -- the main per-check cost).
        cand_asps = []
        need = {q_asp["problem_text"], q_asp["method_text"], q_asp["full_text"]}
        for doc_id, ce in ranked[:TOP_RESULTS]:
            d = all_docs[doc_id]
            c_asp = aspects.extract_aspects(d["title"], d["abstract"])
            cand_asps.append(c_asp)
            need.update([c_asp["problem_text"], c_asp["method_text"], c_asp["full_text"]])
        need = sorted(need)
        vecs = {t: v for t, v in zip(need, self._embed(need))}

        def _sim(a, b):
            if a in vecs and b in vecs:
                return float(vecs[a] @ vecs[b])
            return self.embed_sim(a, b)

        results = []
        for (doc_id, ce), c_asp in zip(ranked[:TOP_RESULTS], cand_asps):
            d = all_docs[doc_id]
            dims, overall, evidence = aspects.compare_dimensions(q_asp, c_asp, _sim)
            results.append({
                "title": d["title"], "abstract": d["abstract"][:400],
                "source": d["source"], "venue": d.get("venue", ""), "year": d.get("year"),
                "url": d.get("url", ""),
                "semantic_similarity": round(dense_sim.get(doc_id, 0.0), 3),
                "rerank_score": round(1 / (1 + math.exp(-float(ce))), 3),
                "dimensions": dims, "overall_overlap": overall, "evidence": evidence,
            })

        best = results[0] if results else None
        novelty = round(100 * (1 - best["overall_overlap"])) if best else 100
        verdict = ("Highly Novel" if novelty >= 70 else
                   "Moderately Novel" if novelty >= 45 else "Low Novelty")
        return {
            "novelty_indicator": novelty, "verdict": verdict,
            "best_match": best, "matches": results,
            "sources_ok": src_ok, "sources_failed": src_failed,
            "coverage": {"corpus_ideas": len(self.docs), "live_docs": len(live_docs),
                         "total_compared": len(all_docs)},
            "trend": _trend(live_docs),
            "graph": _graph(title, q_asp, results),
            "explanation": _explain(title, best, novelty),
            "engine": "BGE-M3 + BM25 + RRF + BGE Reranker (hybrid)",
        }


def _trend(live_docs):
    counts = {}
    for d in live_docs:
        if d.get("year"):
            counts[int(d["year"])] = counts.get(int(d["year"]), 0) + 1
    return [{"year": y, "papers": counts[y]} for y in sorted(counts)]


def _graph(title, q_asp, results):
    import networkx as nx
    g = nx.Graph()
    g.add_node("YOU", label=title[:40], type="query")
    terms = set(q_asp["tech_terms"]) | set(q_asp["method_terms"])
    for t in sorted(terms)[:6]:
        g.add_node(f"term:{t}", label=t, type="term")
        g.add_edge("YOU", f"term:{t}", weight=1)
    for i, r in enumerate(results[:4]):
        nid = f"match{i}"
        g.add_node(nid, label=r["title"][:40], type="match")
        g.add_edge("YOU", nid, weight=round(1 - r["overall_overlap"], 2))
        shared = set(r["evidence"]["shared_tech"]) | set(r["evidence"]["shared_methods"])
        for t in sorted(shared)[:4]:
            g.add_node(f"term:{t}", label=t, type="term")
            g.add_edge(nid, f"term:{t}", weight=1)
    nodes = [{"id": n, "label": d.get("label", n), "type": d.get("type", "")}
             for n, d in g.nodes(data=True)]
    edges = [{"source": u, "target": v} for u, v in g.edges()]
    return {"nodes": nodes, "edges": edges}


def _explain(title, best, novelty):
    if not best:
        return "No comparable work was retrieved from any source, so coverage is too limited to judge this idea."
    ev = best["evidence"]
    parts = [f"The closest existing work is \"{best['title']}\" ({best['source']}), "
             f"with {round(best['overall_overlap'] * 100)}% overall overlap across the five dimensions."]
    if ev["shared_tech"] or ev["shared_methods"]:
        shared = ", ".join(ev["shared_tech"] + ev["shared_methods"])
        parts.append(f"You share: {shared}.")
    if ev["only_in_yours"]:
        parts.append(f"Only in your idea: {', '.join(ev['only_in_yours'])} -- this is where your contribution can come from.")
    if ev["only_in_existing"]:
        parts.append(f"Existing work already uses {', '.join(ev['only_in_existing'])} -- consider whether adding one of these strengthens your project.")
    parts.append(f"Estimated novelty indicator: {novelty}/100. This is an estimate from retrieved evidence, not a certificate of originality.")
    return " ".join(parts)


_engine = None


def get_engine():
    global _engine
    if _engine is None:
        _engine = Engine()
    return _engine
