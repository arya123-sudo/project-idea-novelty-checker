"""
Own-Model Demo — a SEPARATE prototype that runs on OUR fine-tuned model
and OUR dataset. The original prototype is untouched.

Run:
    pip install fastapi uvicorn sentence-transformers faiss-cpu
    python app.py
Then open http://localhost:8000
"""
import csv
from pathlib import Path

import faiss
import numpy as np
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

HERE = Path(__file__).parent
TRACK = HERE.parent
MODEL_PATH = TRACK / "our-model"
IDEAS_CSV = TRACK / "dataset" / "ideas_dataset.csv"

print("Loading OUR fine-tuned model ...")
model = SentenceTransformer(str(MODEL_PATH))

rows = list(csv.DictReader(open(IDEAS_CSV)))
texts = [f"{r['title']}. {r['abstract']}" for r in rows]
embs = model.encode(texts, normalize_embeddings=True).astype("float32")
index = faiss.IndexFlatIP(embs.shape[1])
index.add(embs)
print(f"Indexed {len(rows)} ideas from OUR dataset.")

app = FastAPI(title="Novelty Checker — Own Model Demo")


class CheckRequest(BaseModel):
    title: str
    abstract: str = ""


@app.get("/")
def home():
    return FileResponse(HERE / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "model": "our fine-tuned MiniLM", "dataset_ideas": len(rows)}


@app.post("/api/check")
def check(req: CheckRequest):
    query = f"{req.title}. {req.abstract}".strip()
    q = model.encode([query], normalize_embeddings=True).astype("float32")
    sims, idxs = index.search(q, 3)
    matches = [
        {
            "title": rows[i]["title"],
            "domain": rows[i]["domain"],
            "year": rows[i]["year"],
            "similarity_pct": round(float(s) * 100, 1),
        }
        for s, i in zip(sims[0], idxs[0])
    ]
    max_sim = float(sims[0][0])
    novelty = round(100 * (1 - max_sim), 1)
    verdict = "Highly Novel" if novelty >= 70 else "Moderately Novel" if novelty >= 45 else "Low Novelty"
    return {"novelty_score": novelty, "verdict": verdict, "matches": matches}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
