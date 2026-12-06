"""Novelty Checker v2 — Gradio front-end for the hybrid engine.
Engine: BGE-M3 + BM25 + FAISS + RRF + BGE Reranker + 5-dimension analysis.
Models load lazily on the first check (about 2 minutes); later checks are faster.
"""
import gradio as gr

try:
    import spaces
    gpu = spaces.GPU(duration=240)
except Exception:  # local run without the spaces package
    def gpu(fn):
        return fn

_engine = None


def get_engine():
    global _engine
    if _engine is None:
        import torch
        from engine import Engine
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Initialising engine on {device} ...")
        _engine = Engine(device=device)
    return _engine


def bar(pct):
    filled = int(round(pct / 10))
    return "█" * filled + "░" * (10 - filled)


DIM_LABEL = {"problem": "Problem", "method": "Method", "technology": "Technology",
             "features": "Features", "contribution_overlap": "Contribution"}


@gpu
def run_check(title, abstract):
    if not title.strip() or not abstract.strip():
        return "Please enter both a title and an abstract.", "", "", []
    r = get_engine().check(title.strip(), abstract.strip())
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
                "*First check loads the models and can take ~2 minutes. "
                "The indicator is an estimate from retrieved evidence, not a certificate of originality.*")
    title = gr.Textbox(label="Project Title",
                       placeholder="Automatic Classroom Attendance using Facial Recognition")
    abstract = gr.Textbox(label="Abstract / Description", lines=5,
                          placeholder="A camera identifies students entering the classroom and records their attendance automatically...")
    btn = gr.Button("Analyse Novelty", variant="primary")
    head = gr.Markdown()
    dims = gr.Markdown()
    expl = gr.Markdown()
    table = gr.Dataframe(headers=["Top matches", "Source", "Year", "Semantic", "Overlap", "Link"],
                         wrap=True)
    btn.click(run_check, [title, abstract], [head, dims, expl, table])

if __name__ == "__main__":
    demo.launch()
