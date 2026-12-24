from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.rag_engine import HybridRAGEngine


class QueryRequest(BaseModel):
    query: str = Field(min_length=2, max_length=300)
    top_k: int = Field(default=3, ge=1, le=6)


class VerifyClaimRequest(BaseModel):
    query: str = Field(min_length=2)
    candidate_answer: str = Field(min_length=2)


def create_app() -> FastAPI:
    app = FastAPI(title="CiteGuard — Hybrid-Search RAG & Hallucination Evaluator", version="1.0.0")
    engine = HybridRAGEngine()

    @app.get("/", response_class=HTMLResponse)
    def ui() -> str:
        return UI_HTML

    @app.post("/api/v1/rag/query")
    def rag_query(req: QueryRequest):
        return engine.answer_query(req.query, top_k=req.top_k)

    @app.post("/api/v1/rag/verify")
    def verify_claim(req: VerifyClaimRequest):
        retrieved = engine.retrieve(req.query, top_k=3)
        return {"verification": engine.verify_faithfulness(req.candidate_answer, retrieved), "retrieved_chunks": retrieved}

    @app.get("/api/v1/rag/benchmark")
    def benchmark():
        return engine.run_benchmark()

    return app


UI_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>CiteGuard — Hybrid-Search RAG & Hallucination Evaluator</title>
  <style>
    body { font-family: system-ui, sans-serif; margin: 0; background: #0f172a; color: #f8fafc; padding: 28px; }
    .wrap { max-width: 980px; margin: 0 auto; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 18px; margin-bottom: 16px; }
    input { width: 70%; padding: 10px; border-radius: 8px; border: 1px solid #475569; background: #0f172a; color: #fff; }
    button { background: #2563eb; color: #fff; border: none; padding: 10px 16px; border-radius: 8px; cursor: pointer; font-weight: 600; margin-left: 8px; }
    .badge { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; background: #166534; color: #dcfce7; }
    .chunk { background: #0f172a; padding: 12px; border-radius: 8px; margin-top: 10px; border: 1px solid #334155; font-size: 13px; }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>CiteGuard — Hybrid-Search RAG & Hallucination Evaluator</h1>
    <p style="color:#94a3b8;">BM25 + Vector Search (Reciprocal Rank Fusion) • Citation Groundedness Verification • Recall@K & MRR Benchmark</p>
    <div class="card">
      <input id="q" value="What PSI threshold triggers ML model retraining?" />
      <button onclick="ask()">Run Hybrid RAG</button>
      <button onclick="runBench()" style="background:#0f766e;">Run Eval Benchmark</button>
    </div>
    <div class="card" id="answerBox"><h3>Grounded Answer</h3><p id="ans" style="color:#cbd5e1;">Ask a question to inspect Hybrid RRF scores and faithfulness verification.</p><div id="verdict"></div></div>
    <div class="card"><h3>Retrieved Evidence Chunks (BM25 + Vector + RRF)</h3><div id="chunks"></div></div>
  </div>
  <script>
    async function ask() {
      const d = await fetch('/api/v1/rag/query', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({ query: document.getElementById('q').value, top_k: 3 }) }).then(r => r.json());
      document.getElementById('ans').textContent = d.answer;
      document.getElementById('verdict').innerHTML = `<span class="badge">${d.faithfulness.verdict} (Faithfulness: ${d.faithfulness.faithfulness_score})</span>`;
      document.getElementById('chunks').innerHTML = d.retrieved_chunks.map(c => `<div class="chunk"><strong>${c.doc_id} — ${c.title}</strong> (BM25: ${c.bm25_score} | Vector: ${c.vector_score} | RRF: ${c.rrf_score})<br/>${c.text}</div>`).join('');
    }
    async function runBench() {
      const b = await fetch('/api/v1/rag/benchmark').then(r => r.json());
      document.getElementById('ans').textContent = `Benchmark across ${b.eval_queries} queries -> Recall@1: ${b.recall_at_1}, Recall@3: ${b.recall_at_3}, MRR: ${b.mrr}`;
      document.getElementById('verdict').innerHTML = '<span class="badge">EVAL COMPLETE</span>';
    }
  </script>
</body>
</html>"""

app = create_app()
