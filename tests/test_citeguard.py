from fastapi.testclient import TestClient
from app.main import create_app
from app.rag_engine import HybridRAGEngine


def test_01_hybrid_retrieval_finds_exact_error_code():
    eng = HybridRAGEngine()
    res = eng.retrieve("What is ERR-503?", top_k=3)
    assert res[0]["doc_id"] == "DOC-101"


def test_02_hybrid_retrieval_finds_psi_drift_policy():
    eng = HybridRAGEngine()
    res = eng.retrieve("PSI threshold model retraining", top_k=3)
    assert res[0]["doc_id"] == "DOC-105"


def test_03_hybrid_retrieval_finds_csv_security_doc():
    eng = HybridRAGEngine()
    res = eng.retrieve("prevent CSV formula injection", top_k=3)
    assert res[0]["doc_id"] == "DOC-106"


def test_04_grounded_answer_passes_faithfulness_check():
    eng = HybridRAGEngine()
    out = eng.answer_query("What HTTP status code does Token Bucket return?")
    assert out["citations"] == ["DOC-103"]
    assert out["faithfulness"]["verdict"] == "GROUNDED"


def test_05_hallucinated_claim_flagged_as_hallucination_risk():
    eng = HybridRAGEngine()
    chunks = eng.retrieve("PostgreSQL indexing", top_k=2)
    check = eng.verify_faithfulness("Quantum blockchain Mars rockets require zero SQL indexes.", chunks)
    assert check["verdict"] == "HALLUCINATION_RISK"


def test_06_out_of_domain_query_triggers_safe_refusal():
    eng = HybridRAGEngine()
    out = eng.answer_query("Who won the 1998 FIFA World Cup?")
    assert out["citations"] == []
    assert out["faithfulness"]["verdict"] == "SAFE_REFUSAL"


def test_07_benchmark_achieves_high_recall_and_mrr():
    eng = HybridRAGEngine()
    b = eng.run_benchmark()
    assert b["recall_at_3"] == 1.0
    assert b["mrr"] >= 0.85


def test_08_api_query_endpoint_returns_200():
    c = TestClient(create_app())
    r = c.post("/api/v1/rag/query", json={"query": "PII masking before LLM", "top_k": 3})
    assert r.status_code == 200 and r.json()["citations"] == ["DOC-104"]


def test_09_api_verify_endpoint_detects_hallucination():
    c = TestClient(create_app())
    r = c.post("/api/v1/rag/verify", json={"query": "rate limiting", "candidate_answer": "Bananas fly over purple galaxies."})
    assert r.status_code == 200 and r.json()["verification"]["verdict"] == "HALLUCINATION_RISK"


def test_10_ui_and_benchmark_endpoints_work():
    c = TestClient(create_app())
    assert c.get("/").status_code == 200
    assert c.get("/api/v1/rag/benchmark").status_code == 200
