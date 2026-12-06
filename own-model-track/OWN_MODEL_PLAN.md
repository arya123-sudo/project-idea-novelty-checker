# Own Dataset + Own Trained Model — Plan
### Mini-Project: AI-Based Project Idea Novelty Checker
**Date:** 6 Dec 2026 · **Status:** Plan ready, not yet started
**Rule #1: The current prototype is FROZEN. Nothing in this plan touches the live demo, the Render server, the GitHub Pages version, or the existing repo code. All work happens in this separate `own-model-track/` folder (and later, a separate branch/folder if the team wants it in the repo).**

---

## 1. Why we are doing this (sir's feedback, 6 Dec 2026)

- Sir liked the prototype — it is good for the presentation as-is.
- His concern: the prototype uses a ready-made pretrained model + live APIs (arXiv, GitHub, Semantic Scholar, OpenAlex). On a resume that reads as "connected APIs," which anyone can do.
- What he asked for: **our own dataset** (even ~100 rows is enough) and **a model trained by us**, with the analysis based on that trained model.
- Honest naming: what we will train is our own **fine-tuned language model** (Sentence-BERT / MiniLM, an encoder model). It is NOT a generative LLM built from scratch, and we will never claim that — a from-scratch LLM (e.g. MiniMind) needs lakhs of text examples and a GPU for hours, and its output cannot produce trustworthy similarity scores anyway.

## 2. The idea in one line

Take the same MiniLM model the prototype uses, **fine-tune it on our own labelled dataset of project-idea pairs**, then **test our trained model against the original pretrained model** on held-out pairs. The novelty analysis in the final report is based on *our* model, and the before/after numbers are the proof.

## 3. Our own dataset (the part that is 100% ours)

Two files, already seeded in `dataset/`:

### 3a. `ideas_dataset.csv` — the ideas table
Columns: `idea_id, title, abstract, domain, tech_stack, year, source`
- Seeded with the existing 36 sample projects (marked `sample_seed_replace_with_collected` in `source` — they are a starting sample, NOT the real department archive; we say this honestly everywhere).
- **Target: 100 rows.** How we get there (team task, ~2–3 days part-time):
  - Collect real past project titles/abstracts from the department, seniors, and our own batch (with permission) — replace seed rows as real ones arrive.
  - Add ideas from published student-project lists and our own brainstormed ideas, labelled by source.
  - Fill `domain` and `tech_stack` for every row (this is the "columns" work sir mentioned).

### 3b. `pairs_dataset.csv` — the training table (this is what the model learns from)
Columns: `pair_id, idea_a, idea_b, label, relation`
- `label = 1` → duplicate/similar idea (wording may differ, meaning is the same)
- `label = 0` → different ideas
- Seeded with the existing 60 labelled pairs (30 similar / 30 different).
- **Target: 120–150 pairs**, balanced between 1s and 0s. Each team member writes 15–20 new pairs: take an idea, rewrite it in completely different words (label 1), and pair ideas from different domains (label 0). Paraphrased duplicates are the most valuable rows — they are exactly what keyword search misses.

### Labelling rules (so the dataset is defensible in viva)
- Label the *idea*, not the words: same problem + same method = 1, even if every word changed.
- Same domain but different problem = 0 (e.g. two different agriculture apps are not duplicates).
- When two members disagree on a label, discuss and keep the majority call — note it, don't hide it.

## 4. Training our model (fine-tuning)

**Where:** Google Colab (free T4 GPU) — no cost, no local GPU needed. Expected run time: minutes, not hours.
**Base model:** `all-MiniLM-L6-v2` (the same one the prototype uses — so the comparison is fair).
**Method:** contrastive fine-tuning with cosine-similarity loss on our pairs:
- Similar pairs (label 1) are pulled together in embedding space.
- Different pairs (label 0) are pushed apart.
- Starting settings: 3–5 epochs, batch size 16, learning rate 2e-5, 80/20 train/test split (test pairs are NEVER trained on).
**Output:** our trained model saved as `our-model/` + training log (loss per epoch). This folder is the artifact we show: "these weights are ours."
A starter script (`train_finetune.py`) is included in this folder. It is a template to run in Colab once the dataset reaches ~100+ pairs — it has not been run yet, and we will only report numbers after a real run.

## 5. Testing — our model vs the original model (the headline result)

Same held-out test pairs, same metrics, both models:

| Metric | Pretrained MiniLM (baseline) | Our fine-tuned model |
|---|---|---|
| ROC-AUC | 1.000 (on the original 60-pair eval) | — to be measured |
| Precision | 1.000 | — to be measured |
| Recall | 0.933 | — to be measured |
| F1 | 0.966 | — to be measured |
| Best threshold | 0.55 | — to be re-derived |

Rules:
- We report whatever the real numbers are, even if our model only matches the baseline. "Trained on our own data and matched a model pretrained on millions of sentences" is itself a strong, honest result.
- The novelty-score threshold for OUR model is re-derived from OUR test results, not copied from the baseline.
- One extra test: run 5 demo ideas through both models and show where our model catches a paraphrased duplicate better (or admit where it doesn't).

## 6. How this connects to the report & presentation (prototype still untouched)

- The **live demo stays exactly as it is** — sir approved it for presentation.
- The **report** gains one new chapter: "Custom Dataset and Model Training" — dataset design, labelling rules, training setup, before/after table, error analysis.
- The **presentation** gains 1–2 slides: our dataset (screenshot of the CSV), our training run (loss curve), and the comparison table.
- If time remains after the report is safe, we MAY load `our-model/` into a *copy* of the checker to show scores coming from our model — optional, and only in a copy, never by editing the frozen prototype.

## 7. Timeline (fits around classes + DSA plan)

| Day | Work | Owner |
|---|---|---|
| Day 1 | Fill domain/tech_stack for the 36 seed ideas; collect first real ideas | All 4 |
| Day 2–3 | Write new pairs to reach 120–150 total; label-check each other's pairs | All 4 (15–20 pairs each) |
| Day 4 | Colab training run (Arya) + save model, log, loss curve | Arya |
| Day 5 | Evaluation: baseline vs ours, fill the table, 5-idea demo test | Arya + Vajresh |
| Day 6 | Report chapter + 1–2 presentation slides | Bargav + Bhargav Raj |
| Day 7 | Buffer / viva practice with the Q&A below | All 4 |

## 8. Resume lines this earns (honest, usable after the run)

- "Built a custom dataset of 100+ project ideas and 120+ labelled idea pairs for semantic duplicate detection."
- "Fine-tuned a Sentence-BERT (MiniLM) model on the custom dataset using contrastive learning; evaluated against the pretrained baseline with ROC-AUC, precision, recall and F1 on held-out pairs."
- "Deployed a novelty-checking system (FastAPI + FAISS) that scores new project ideas against department projects, research papers and GitHub repositories."

## 9. Viva Q&A — the questions sir will ask

- **"Is this your own model?"** → "The base architecture is MiniLM; the trained weights are ours — we fine-tuned it on our own labelled dataset, and here are the before/after results on data the model never trained on."
- **"Why not train an LLM from scratch?"** → "Our task is similarity measurement, not text generation. A generative LLM trained on ~100 abstracts would only memorise them; an encoder fine-tuned on labelled pairs is the correct tool, and it is also how industry adapts models to a domain."
- **"Is 100 rows enough?"** → "For fine-tuning, yes — we are adjusting a pretrained model, not teaching it language from zero. Our train/test split and held-out metrics show what it actually learned."
- **"Where did the dataset come from?"** → Answer honestly per the `source` column: collected ideas + our labelled pairs; the seed sample is marked as a sample.

## 10. What we will NOT do

- No changes to the frozen prototype, live links, or the submitted deck.
- No claiming an LLM was built from scratch.
- No reporting training results before a real run happens.
- No presenting the 36-project sample as the real department archive.
