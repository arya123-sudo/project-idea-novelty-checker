"""
Fine-tune MiniLM on OUR pairs dataset — starter template.

STATUS: Template, NOT yet run. Run it in Google Colab (free T4 GPU) once
dataset/pairs_dataset.csv reaches ~120-150 pairs. Only report numbers
from a real run.

What it does:
  1. Loads dataset/pairs_dataset.csv (idea_a, idea_b, label 1=similar / 0=different)
  2. Splits 80/20 train/test (test pairs are never trained on)
  3. Evaluates the PRETRAINED base model on the test split (baseline)
  4. Fine-tunes the model on the train split (cosine-similarity loss)
  5. Evaluates OUR fine-tuned model on the same test split
  6. Prints a before/after table (ROC-AUC, precision, recall, F1, best threshold)
     and saves the trained model to our-model/

Colab setup:
  !pip install -q sentence-transformers scikit-learn
  Upload the dataset/ folder, then:  python train_finetune.py
"""

import csv
import random
from pathlib import Path

from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from sentence_transformers import InputExample, SentenceTransformer, losses
from torch.utils.data import DataLoader

BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
PAIRS_CSV = Path(__file__).parent / "dataset" / "pairs_dataset.csv"
OUT_DIR = Path(__file__).parent / "our-model"
SEED = 42


def load_pairs():
    rows = list(csv.DictReader(open(PAIRS_CSV)))
    pairs = [(r["idea_a"], r["idea_b"], float(r["label"])) for r in rows]
    random.Random(SEED).shuffle(pairs)
    cut = int(len(pairs) * 0.8)
    return pairs[:cut], pairs[cut:]


def evaluate(model, test_pairs):
    """Cosine similarity of each test pair -> metrics vs true labels."""
    sims, labels = [], []
    for a, b, lab in test_pairs:
        ea, eb = model.encode([a, b], normalize_embeddings=True)
        sims.append(float(ea @ eb))
        labels.append(int(lab))
    auc = roc_auc_score(labels, sims)
    # Best threshold by F1 on the test split (report it, don't hide it)
    best = (0.0, 0.5)
    for t in [x / 100 for x in range(20, 91)]:
        pred = [1 if s >= t else 0 for s in sims]
        f1 = f1_score(labels, pred, zero_division=0)
        if f1 > best[0]:
            best = (f1, t)
    pred = [1 if s >= best[1] else 0 for s in sims]
    return {
        "roc_auc": auc,
        "precision": precision_score(labels, pred, zero_division=0),
        "recall": recall_score(labels, pred, zero_division=0),
        "f1": f1_score(labels, pred, zero_division=0),
        "threshold": best[1],
    }


def main():
    train_pairs, test_pairs = load_pairs()
    print(f"train pairs: {len(train_pairs)}  test pairs: {len(test_pairs)}")

    model = SentenceTransformer(BASE_MODEL)

    print("\n--- Baseline (pretrained, before our training) ---")
    base = evaluate(model, test_pairs)
    print(base)

    examples = [InputExample(texts=[a, b], label=lab) for a, b, lab in train_pairs]
    loader = DataLoader(examples, shuffle=True, batch_size=16)
    loss = losses.CosineSimilarityLoss(model)

    model.fit(
        train_objectives=[(loader, loss)],
        epochs=4,
        warmup_steps=10,
        output_path=str(OUT_DIR),
        show_progress_bar=True,
    )

    print("\n--- Ours (fine-tuned on our dataset) ---")
    ours = evaluate(model, test_pairs)
    print(ours)

    print("\n=== BEFORE vs AFTER (held-out test pairs) ===")
    for k in ["roc_auc", "precision", "recall", "f1", "threshold"]:
        print(f"{k:10s}  pretrained: {base[k]:.3f}   ours: {ours[k]:.3f}")
    print(f"\nTrained model saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
