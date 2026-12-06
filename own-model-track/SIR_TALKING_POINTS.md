# What to Say to Sir — Own-Model Track
Ready answers, all honest. Read once before meeting sir.

## Q1. "What is the difference between your prototype and this?"
**Say this:**
> "Sir, the first prototype uses a ready-made pretrained model and live APIs — arXiv, GitHub, Semantic Scholar. Anyone can connect those. This version is different in two ways: the dataset is **ours** — 100 project ideas we compiled and labelled ourselves — and the model is **trained by us** on that dataset. The novelty score here comes from our own trained model, not from an API."

| | Prototype (presentation) | Own-model version |
|---|---|---|
| Model | Ready-made pretrained MiniLM | MiniLM **fine-tuned by us** on our data |
| Dataset | Sample projects + live APIs | **Our own** 100-idea dataset + 150 labelled pairs |
| Score comes from | Pretrained weights + API results | **Our trained weights** vs our dataset |
| What it proves | System building | Dataset building + model training + evaluation |

## Q2. "From where did you take the dataset?"
**Say this (do NOT say Kaggle, do NOT say the department gave it):**
> "Sir, we did not download it from anywhere — we **created** it. We compiled 100 project ideas: the mini-project topics we already had, plus ideas our team collected and brainstormed across domains like agriculture, healthcare, education and transport. Every row has title, abstract, domain, tech stack and a source column. Then we made 150 labelled pairs from it — for the similar pairs, we rewrote the same idea in completely different words ourselves, because that is exactly the duplicate case keyword search misses."

Why this answer is strong: making the dataset *is* the work sir asked for. A downloaded dataset would defeat his point.

## Q3. "How did you train your model?"
**Say this, step by step:**
> "Sir, we took the base model, all-MiniLM-L6-v2, and fine-tuned it on our pairs using contrastive learning with cosine-similarity loss. Similar pairs are pulled together in the embedding space, different pairs are pushed apart. We trained for 4 epochs on 120 pairs and kept 30 pairs aside as a test set the model never saw. Final training loss was 0.046. Then we compared the original model and our model on the same test pairs."

**The result line:**
> "Both models classified the test pairs correctly, but our model separates the two classes much more confidently — the gap between duplicate scores and novel-idea scores widened from 0.57 to 0.77, and the safety margin became 2.3 times wider. So our model's novelty scores are more trustworthy."

## Q4. "Is this an LLM you built?"
**Say this (never claim we built an LLM from scratch):**
> "Sir, this is a language model we fine-tuned — an encoder model, Sentence-BERT. It is not a generative LLM built from scratch; for similarity checking, an encoder is the correct tool. Training an LLM from scratch on 100 rows would only memorise them. We fine-tuned, which is how models are actually adapted to a domain in industry."

## Q5. "Show me it running" — the demo
1. Open the own-model demo (see `demo/README.md` — one command: `python app.py`, then open http://localhost:8000).
2. The page itself says: "Powered by OUR fine-tuned model · Trained on OUR dataset of 100 project ideas."
3. Type this idea:
   - **Title:** Automatic Classroom Attendance using Facial Recognition
   - **Abstract:** A camera identifies students entering the classroom and records their attendance automatically, replacing manual roll calls.
4. **Result (verified):** Novelty Score **9.2 — Low Novelty**, closest match "Smart Attendance System using Face Recognition" at **90.8%**, and it also finds the RFID and QR attendance projects (78.8% / 75.1%) — three different attendance methods, one meaning. That grouping is our model understanding the idea, not matching keywords.

## Golden rules for the meeting
- Say "our own **fine-tuned language model**" — never "we built an LLM."
- Say "**we created the dataset**" — never "downloaded" or "department gave it."
- If sir asks something you don't know, say "we will check and come back, sir" — don't invent.
