# CiteGuard — Hybrid-Search RAG & Hallucination Evaluator

Production-oriented RAG architecture combining **BM25 lexical search + TF-IDF cosine vector search via Reciprocal Rank Fusion (RRF)**, an automated **Faithfulness / Hallucination Guardrail**, and a **Recall@K + MRR evaluation suite**.

## Quick Start
```bash
pip install -r requirements.txt
python -m pytest -v
uvicorn app.main:app --port 8000
```
Open **`http://127.0.0.1:8000`** in Chrome!
