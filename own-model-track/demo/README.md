# Own-Model Demo — How to Run

A separate demo prototype that runs on **our fine-tuned model** and **our dataset**.
The main prototype is untouched.

## You need
- The `own-model-track/` folder (from this repo) **plus** the `our-model/` folder placed inside it (the trained weights, 87 MB — shared separately, not on GitHub).
- Python 3.10+

## Run (3 steps)
```bash
cd own-model-track/demo
pip install fastapi uvicorn sentence-transformers faiss-cpu
python app.py
```
Open **http://localhost:8000** in the browser. First start takes ~30–60 seconds (model loading + indexing the 100 ideas).

## Demo script for sir
Type:
- **Title:** Automatic Classroom Attendance using Facial Recognition
- **Abstract:** A camera identifies students entering the classroom and records their attendance automatically, replacing manual roll calls.

Verified result: **Novelty Score 9.2 — Low Novelty**, closest match "Smart Attendance System using Face Recognition" **90.8%**, followed by the RFID (78.8%) and QR-code (75.1%) attendance projects — three methods, one idea, grouped by meaning, not keywords.
