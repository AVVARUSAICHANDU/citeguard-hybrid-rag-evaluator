from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9_-]+")


@dataclass
class DocChunk:
    doc_id: str
    title: str
    text: str


DEFAULT_CORPUS: List[DocChunk] = [
    DocChunk("DOC-101", "SLA & Incident Escalation Policy", "SEV-1 production outages require acknowledgement within 15 minutes and immediate escalation to the Incident Commander. Error code ERR-503 indicates circuit breaker protection is active."),
    DocChunk("DOC-102", "PostgreSQL Indexing Guidelines", "For analytics tables exceeding 100K rows, create composite B-Tree indexes on (metric_date, region) and (category, channel) to keep p95 query latency under 100ms."),
    DocChunk("DOC-103", "API Rate Limiting Standards", "Public endpoints enforce Token Bucket rate limiting of 60 requests per minute per API key and return HTTP 429 with a Retry-After header when quotas are exceeded."),
    DocChunk("DOC-104", "Data Privacy & PII Handling", "Customer emails, phone numbers, and government IDs must be masked or redacted before sending prompts to external LLM APIs or writing to application logs."),
    DocChunk("DOC-105", "Model Drift & Retraining Policy", "Production ML models are monitored weekly using Population Stability Index (PSI) and KS-test. A PSI score above 0.20 triggers mandatory feature audit and retraining."),
    DocChunk("DOC-106", "CSV Export Security Standard", "All user-facing CSV exports must sanitize cells starting with =, +, -, or @ by prefixing a single quote to prevent spreadsheet formula injection."),
]


STOPWORDS = {"the", "a", "an", "is", "are", "was", "were", "who", "what", "when", "where", "how", "why", "which", "to", "for", "of", "in", "on", "and", "or", "with", "that", "this", "be", "by", "as", "it", "from", "do", "does", "we", "should"}


def tokenize(text: str) -> List[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class HybridRAGEngine:
    """Combines BM25 lexical search + TF-IDF cosine vector search via Reciprocal Rank Fusion (RRF)."""

    def __init__(self, chunks: List[DocChunk] | None = None):
        self.chunks = chunks or list(DEFAULT_CORPUS)
        self._doc_tokens = [tokenize(c.title + " " + c.text) for c in self.chunks]
        self._doc_lens = [len(t) for t in self._doc_tokens]
        self._avgdl = sum(self._doc_lens) / max(len(self._doc_lens), 1)
        self._df: Counter = Counter()
        for toks in self._doc_tokens:
            for term in set(toks):
                self._df[term] += 1

        # Build normalized TF-IDF dense vector matrix in NumPy
        self._vocab = {term: idx for idx, term in enumerate(sorted(self._df.keys()))}
        n_docs = len(self.chunks)
        self._idf = np.array([math.log((1 + n_docs) / (1 + self._df[t])) + 1.0 for t in sorted(self._df.keys())])
        self._tfidf_matrix = np.vstack([self._encode_vector(toks) for toks in self._doc_tokens])

    def _encode_vector(self, tokens: List[str]) -> np.ndarray:
        vec = np.zeros(len(self._vocab), dtype=float)
        counts = Counter(tokens)
        for term, cnt in counts.items():
            idx = self._vocab.get(term)
            if idx is not None:
                vec[idx] = cnt * self._idf[idx]
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> List[float]:
        q_tokens = tokenize(query)
        n_docs = len(self.chunks)
        scores = []
        for idx, doc_toks in enumerate(self._doc_tokens):
            tf = Counter(doc_toks)
            dl = self._doc_lens[idx]
            score = 0.0
            for term in q_tokens:
                if term not in tf:
                    continue
                df = self._df[term]
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf[term] + k1 * (1.0 - b + b * (dl / max(self._avgdl, 1.0)))
                score += idf * ((tf[term] * (k1 + 1.0)) / max(denom, 1e-9))
            scores.append(score)
        return scores

    def _vector_scores(self, query: str) -> List[float]:
        q_vec = self._encode_vector(tokenize(query))
        sims = self._tfidf_matrix @ q_vec
        return [float(x) for x in sims]

    def retrieve(self, query: str, top_k: int = 3, rrf_k: int = 60) -> List[Dict[str, object]]:
        bm25 = self._bm25_scores(query)
        vec = self._vector_scores(query)

        bm25_order = np.argsort(bm25)[::-1]
        vec_order = np.argsort(vec)[::-1]
        bm25_rank = {int(doc_idx): rank + 1 for rank, doc_idx in enumerate(bm25_order)}
        vec_rank = {int(doc_idx): rank + 1 for rank, doc_idx in enumerate(vec_order)}

        fused = []
        for i, chunk in enumerate(self.chunks):
            rrf_score = (1.0 / (rrf_k + bm25_rank[i])) + (1.0 / (rrf_k + vec_rank[i]))
            fused.append({
                "doc_id": chunk.doc_id,
                "title": chunk.title,
                "text": chunk.text,
                "bm25_score": round(bm25[i], 4),
                "vector_score": round(vec[i], 4),
                "rrf_score": round(rrf_score, 5),
            })

        fused.sort(key=lambda x: (x["bm25_score"] + x["vector_score"] > 0, x["rrf_score"]), reverse=True)
        return fused[:top_k]

    def verify_faithfulness(self, answer: str, retrieved: List[Dict[str, object]]) -> Dict[str, object]:
        stopwords = {"the", "a", "an", "is", "are", "to", "for", "of", "in", "on", "and", "or", "with", "that", "this", "be", "by", "as", "it", "from"}
        ans_tokens = [t for t in tokenize(answer) if t not in stopwords and len(t) > 2]
        if not ans_tokens:
            return {"faithfulness_score": 0.0, "verdict": "UNSUPPORTED", "unsupported_terms": []}

        ctx_tokens = set()
        for r in retrieved:
            ctx_tokens.update(tokenize(str(r["title"]) + " " + str(r["text"])))

        supported = [t for t in ans_tokens if t in ctx_tokens]
        unsupported = sorted(set(t for t in ans_tokens if t not in ctx_tokens))
        score = round(len(supported) / len(ans_tokens), 3)
        verdict = "GROUNDED" if score >= 0.75 else ("PARTIALLY_GROUNDED" if score >= 0.45 else "HALLUCINATION_RISK")
        return {"faithfulness_score": score, "verdict": verdict, "unsupported_terms": unsupported[:10]}

    def answer_query(self, query: str, top_k: int = 3) -> Dict[str, object]:
        retrieved = self.retrieve(query, top_k=top_k)
        best = retrieved[0] if retrieved else None
        if not best or (best["bm25_score"] == 0.0 and best["vector_score"] == 0.0):
            return {
                "query": query,
                "answer": "Insufficient grounded evidence in the knowledge base to answer this question safely.",
                "citations": [],
                "faithfulness": {"faithfulness_score": 1.0, "verdict": "SAFE_REFUSAL", "unsupported_terms": []},
                "retrieved_chunks": retrieved,
            }

        answer = f"{best['text']} [{best['doc_id']}]"
        faith = self.verify_faithfulness(answer, retrieved)
        return {
            "query": query,
            "answer": answer,
            "citations": [best["doc_id"]],
            "faithfulness": faith,
            "retrieved_chunks": retrieved,
        }

    def run_benchmark(self) -> Dict[str, object]:
        eval_set = [
            ("What does ERR-503 mean during a SEV-1 outage?", "DOC-101"),
            ("Which composite indexes should we add for 100K+ PostgreSQL rows?", "DOC-102"),
            ("What HTTP status code is returned for Token Bucket rate limiting?", "DOC-103"),
            ("How should PII like emails and phone numbers be handled before LLM calls?", "DOC-104"),
            ("What PSI threshold triggers ML model retraining?", "DOC-105"),
            ("How do we prevent CSV formula injection?", "DOC-106"),
        ]
        hits_at_1 = 0
        hits_at_3 = 0
        rr_sum = 0.0
        for q, expected_id in eval_set:
            res = self.retrieve(q, top_k=3)
            ids = [r["doc_id"] for r in res]
            if ids and ids[0] == expected_id:
                hits_at_1 += 1
            if expected_id in ids:
                hits_at_3 += 1
                rr_sum += 1.0 / (ids.index(expected_id) + 1)
        n = len(eval_set)
        return {
            "eval_queries": n,
            "recall_at_1": round(hits_at_1 / n, 3),
            "recall_at_3": round(hits_at_3 / n, 3),
            "mrr": round(rr_sum / n, 3),
        }
