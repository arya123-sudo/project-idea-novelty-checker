"""Aspect extraction for the 5-dimension comparison.

Dimensions (from the IdeaVault AI 2.0 design):
  Problem, Method, Technology, Features, Contribution.

Extraction is dictionary + pattern based (transparent and explainable in a
viva). If a Gemini API key is configured, main.py may additionally ask the
LLM to explain the result -- the numbers always come from here.
"""
import re

TECH_TERMS = [
    "face recognition", "facial recognition", "fingerprint", "rfid", "qr code",
    "barcode", "nfc", "gps", "iot", "sensor", "camera", "drone", "raspberry pi",
    "arduino", "esp32", "blockchain", "android", "web app", "website", "mobile app",
    "chatbot", "whatsapp", "sms", "cloud", "bluetooth", "wifi", "solar",
    "voice", "speech recognition", "ocr", "gps tracking", "biometric",
]

METHOD_TERMS = [
    "machine learning", "deep learning", "cnn", "convolutional", "lstm", "rnn",
    "transformer", "random forest", "svm", "support vector", "decision tree",
    "regression", "classification", "clustering", "nlp", "natural language",
    "computer vision", "image processing", "forecasting", "prediction",
    "recommendation", "sentiment analysis", "object detection", "yolo",
    "reinforcement learning", "time series", "neural network",
]

FEATURE_HINTS = [
    "alert", "notification", "dashboard", "report", "tracking", "real-time",
    "real time", "automatic", "automated", "manual", "offline", "online",
    "payment", "booking", "history", "prediction", "detection", "monitoring",
    "management", "registration", "login", "feedback", "rating", "map",
]


def _find_terms(text, vocab):
    t = " " + text.lower() + " "
    return sorted({v for v in vocab if v in t})


def extract_aspects(title, abstract):
    text = f"{title}. {abstract}"
    sentences = [s.strip() for s in re.split(r"[.!?]", abstract) if s.strip()]
    return {
        "problem_text": (title + ". " + (sentences[0] if sentences else "")).strip(),
        "method_text": " ".join(s for s in sentences if _find_terms(s, METHOD_TERMS)) or text,
        "tech_terms": _find_terms(text, TECH_TERMS),
        "method_terms": _find_terms(text, METHOD_TERMS),
        "feature_terms": _find_terms(text, FEATURE_HINTS),
        "full_text": text,
    }


def _jaccard(a, b):
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return None  # no evidence either side
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def compare_dimensions(q, c, embed_sim):
    """q, c: aspect dicts. embed_sim(a_text, b_text) -> cosine 0..1.
    Returns per-dimension overlap scores 0..1 plus evidence lists."""
    problem = embed_sim(q["problem_text"], c["problem_text"])
    method_emb = embed_sim(q["method_text"], c["method_text"])
    method_j = _jaccard(q["method_terms"], c["method_terms"])
    method = method_emb if method_j is None else 0.5 * method_emb + 0.5 * method_j
    tech_j = _jaccard(q["tech_terms"], c["tech_terms"])
    tech = tech_j if tech_j is not None else embed_sim(q["full_text"], c["full_text"]) * 0.5
    feat_j = _jaccard(q["feature_terms"], c["feature_terms"])
    feat_emb = embed_sim(q["full_text"], c["full_text"])
    features = feat_emb if feat_j is None else 0.5 * feat_emb + 0.5 * feat_j
    q_novel_terms = (set(q["tech_terms"]) | set(q["method_terms"]) | set(q["feature_terms"])) - \
                    (set(c["tech_terms"]) | set(c["method_terms"]) | set(c["feature_terms"]))
    all_q_terms = set(q["tech_terms"]) | set(q["method_terms"]) | set(q["feature_terms"])
    contribution_new = (len(q_novel_terms) / len(all_q_terms)) if all_q_terms else 0.0
    dims = {
        "problem": round(float(problem), 3),
        "method": round(float(method), 3),
        "technology": round(float(tech), 3),
        "features": round(float(features), 3),
        "contribution_overlap": round(1.0 - contribution_new, 3),
    }
    weights = {"problem": 0.30, "method": 0.25, "technology": 0.15,
               "features": 0.20, "contribution_overlap": 0.10}
    overall = sum(dims[k] * weights[k] for k in weights)
    evidence = {
        "shared_tech": sorted(set(q["tech_terms"]) & set(c["tech_terms"])),
        "shared_methods": sorted(set(q["method_terms"]) & set(c["method_terms"])),
        "only_in_yours": sorted(q_novel_terms),
        "only_in_existing": sorted((set(c["tech_terms"]) | set(c["method_terms"])) -
                                   (set(q["tech_terms"]) | set(q["method_terms"]))),
    }
    return dims, round(float(overall), 3), evidence
