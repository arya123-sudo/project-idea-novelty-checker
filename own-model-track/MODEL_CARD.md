# Our Trained Model — Model Card

**What this is:** the Novelty Checker model after fine-tuning on OUR OWN dataset. This is the "base model trained by us" — the novelty analysis in the own-model track runs on these weights, not on a ready-made API.

| Item | Detail |
|---|---|
| Base model | `all-MiniLM-L6-v2` (Sentence-BERT, 384-dim embeddings) |
| What we changed | Fine-tuned the weights on our own labelled pairs — the saved weights are ours |
| Training data | `dataset/pairs_dataset.csv` — 150 labelled pairs (120 train / 30 held-out test) |
| Method | Contrastive learning, cosine-similarity loss |
| Settings | 4 epochs, batch size 16, warmup 10 steps |
| Final train loss | 0.046 |
| Model file | `model.safetensors` — 87 MB, 22M parameters |
| Results | See `RESULTS.md` — separation gap 0.573 → 0.767, class safety margin 2.3× wider |

## Why the model file itself is not in this GitHub folder
The trained weights are a single 87 MB binary file. GitHub's normal file limit and this repo's upload route are not suited to it, so the weights are kept with the project files and can be shared as a download on request. Everything needed to **verify and reproduce** the model is here: the full dataset, the exact training script (`train_finetune.py`), the results, and the model's `config.json` (in `our-model-config/`).

## How to load the model (once you have the `our-model/` folder)
```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("our-model")   # our fine-tuned weights
emb = model.encode(["Smart attendance using face recognition",
                    "Camera-based automatic classroom attendance"])
print(float(emb[0] @ emb[1]))  # high similarity = likely duplicate idea
```

## Honest scope
This is a fine-tuned language model (encoder), not a generative LLM built from scratch. The base architecture is MiniLM; the trained weights, the dataset, and the evaluation are the team's own work.
