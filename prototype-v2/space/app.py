"""Novelty Checker v2 — Gradio front-end for the hybrid engine (ZeroGPU Space).

ZeroGPU economics drive the design:
- Models load ONCE at startup on CPU (unmetered) and the corpus index is built then.
- Click step 1 (no GPU): fetch live sources -- network time never burns GPU quota.
- Click step 2 (@spaces.GPU, duration=60): models move to the GPU, the batched
  analysis runs (target well under 60s), models move back to CPU.
Free-tier quota is billed on the RESERVED duration, so a short, honest duration
is what makes the daily quota stretch across a demo.
"""
import gradio as gr

try:
    import spaces
    gpu = spaces.GPU(duration=60)
except Exception:  # local run without the spaces package
    def gpu(fn):
        return fn

import sources
from engine import Engine

print("Loading engine on CPU (startup, unmetered) ...")
ENGINE = Engine(device="cpu")
print("Engine ready.")


def bar(pct):
    filled = int(round(pct / 10))
    return "█" * filled + "░" * (10 - filled)


DIM_LABEL = {"problem": "Problem", "method": "Method", "technology": "Technology",
             "features": "Features", "contribution_overlap": "Contribution"}


def prepare(title, abstract):
    """Step 1 (CPU/network only): validate + fetch live sources."""
    if not title.strip() or not abstract.strip():
        return {"error": "Please enter both a title and an abstract."}, \
            "Please enter both a title and an abstract."
    live_docs, src_ok, src_failed = sources.fetch_all(title.strip())
    state = {"title": title.strip(), "abstract": abstract.strip(),
             "live_docs": live_docs, "src_ok": src_ok, "src_failed": src_failed}
    return state, (f"Fetched {len(live_docs)} live works "
                   f"({', '.join(src_ok) or 'no sources OK'}) — analysing…")


@gpu
def analyse(state):
    """Step 2 (GPU): hybrid retrieval + reranking + 5-dimension comparison."""
    if not state or state.get("error"):
        msg = (state or {}).get("error", "Nothing to analyse yet.")
        return msg, "", "", []
    import torch
    on_gpu = torch.cuda.is_available()
    if on_gpu:
        ENGINE.to("cuda")
    try:
        r = ENGINE.check(state["title"], state["abstract"],
                         live_docs=state["live_docs"], src_ok=state["src_ok"],
                         src_failed=state["src_failed"])
    finally:
        if on_gpu:
            ENGINE.to("cpu")
    head = (f"# Novelty indicator: {r['novelty_indicator']}/100 — {r['verdict']}\n"
            f"Compared against {r['coverage']['total_compared']} works "
            f"({r['coverage']['corpus_ideas']} from our own dataset + {r['coverage']['live_docs']} live). "
            f"Sources OK: {', '.join(r['sources_ok']) or 'none'}"
            + (f" · failed: {', '.join(r['sources_failed'])}" if r['sources_failed'] else ""))
    dims_md = ""
    if r["best_match"]:
        b = r["best_match"]
        lines = [f"**Closest match:** {b['title']} ({b['source']}) — overall overlap "
                 f"{round(b['overall_overlap'] * 100)}%", ""]
        for k, label in DIM_LABEL.items():
            v = round(b["dimensions"][k] * 100)
            lines.append(f"{label}: {bar(v)} {v}%")
        dims_md = "\n".join(lines)
    rows = [[m["title"], m["source"], m.get("year") or "",
             f"{round(m['semantic_similarity'] * 100)}%",
             f"{round(m['overall_overlap'] * 100)}%", m.get("url", "")]
            for m in r["matches"]]
    return head, dims_md, r["explanation"], rows


with gr.Blocks(title="Novelty Checker v2") as demo:
    gr.Markdown("# Project Idea Novelty Checker — v2\n"
                "Hybrid engine: **BGE-M3 + BM25 + FAISS + RRF + BGE Reranker**, "
                "5-dimension novelty analysis over our own dataset + live papers + GitHub.\n\n"
                "*Models preload when the Space wakes; each check fetches live sources "
                "first, then runs a short GPU analysis. Free ZeroGPU quota is small — "
                "a handful of checks a day. The indicator is an estimate from retrieved "
                "evidence, not a certificate of originality.*")
    title = gr.Textbox(label="Project Title",
                       placeholder="Automatic Classroom Attendance using Facial Recognition")
    abstract = gr.Textbox(label="Abstract / Description", lines=5,
                          placeholder="A camera identifies students entering the classroom and records their attendance automatically...")
    btn = gr.Button("Analyse Novelty", variant="primary")
    status = gr.Markdown()
    state = gr.State()
    head = gr.Markdown()
    dims = gr.Markdown()
    expl = gr.Markdown()
    table = gr.Dataframe(headers=["Top matches", "Source", "Year", "Semantic", "Overlap", "Link"],
                         wrap=True)
    btn.click(prepare, [title, abstract], [state, status]) \
       .then(analyse, [state], [head, dims, expl, table])

if __name__ == "__main__":
    demo.launch()
