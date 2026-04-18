"""
evaluation.py
=============
Evaluation framework for Naive RAG pipeline.
Metrics computed:
    1. Accuracy
  2. Token F1 Score
  3. Faithfulness Score (answer grounded in retrieved context)
  4. Context Relevance (retrieved chunks match query)
  5. Answer Relevance (answer addresses question)
  6. Average Utility Score (weighted aggregate)
"""

import json
import logging
import math
import re
import urllib.request
from collections import Counter
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    return normalize_text(text).split()


# ─────────────────────────────────────────────────────────────
# Metric 1: Accuracy
# ─────────────────────────────────────────────────────────────

def accuracy_score(prediction: str, ground_truth: str) -> float:
    """
    Binary QA accuracy with light normalization.
    Counts as correct if normalized strings are equal or one contains the other.
    """
    pred = normalize_text(prediction)
    gt = normalize_text(ground_truth)
    if not pred or not gt:
        return 0.0
    if pred == gt:
        return 1.0
    if gt in pred or pred in gt:
        return 1.0
    return 0.0


# ─────────────────────────────────────────────────────────────
# Metric 2: Token F1
# ─────────────────────────────────────────────────────────────

def token_f1(prediction: str, ground_truth: str) -> dict[str, float]:
    pred_tokens = Counter(tokenize(prediction))
    gt_tokens = Counter(tokenize(ground_truth))

    common = sum((pred_tokens & gt_tokens).values())
    if common == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    precision = common / sum(pred_tokens.values())
    recall = common / sum(gt_tokens.values())
    f1 = 2 * precision * recall / (precision + recall)
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


# ─────────────────────────────────────────────────────────────
# Cosine similarity (numpy, no ML model required)
# ─────────────────────────────────────────────────────────────

def _tfidf_vector(text: str, vocab: dict[str, int]) -> np.ndarray:
    """Very simple bag-of-words TF vector (no IDF for speed)."""
    tokens = tokenize(text)
    vec = np.zeros(len(vocab))
    for t in tokens:
        if t in vocab:
            vec[vocab[t]] += 1
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def cosine_similarity_texts(text_a: str, text_b: str) -> float:
    vocab = {w: i for i, w in enumerate(set(tokenize(text_a) + tokenize(text_b)))}
    va = _tfidf_vector(text_a, vocab)
    vb = _tfidf_vector(text_b, vocab)
    return float(np.dot(va, vb))


# ─────────────────────────────────────────────────────────────
# Metric 3: Faithfulness (answer grounded in context)
# ─────────────────────────────────────────────────────────────

def faithfulness_score(answer: str, context: str) -> float:
    """
    Sentence-level faithfulness: what fraction of answer sentences
    have reasonable overlap with the context.
    """
    sentences = [s.strip() for s in re.split(r"[.!?]", answer) if len(s.strip()) > 10]
    if not sentences:
        return cosine_similarity_texts(answer, context)

    scores = [cosine_similarity_texts(s, context) for s in sentences]
    return round(float(np.mean(scores)), 4)


# ─────────────────────────────────────────────────────────────
# Metric 4: Context Relevance (retrieved chunks vs query)
# ─────────────────────────────────────────────────────────────

def context_relevance_score(query: str, retrieved_chunks: list[dict]) -> float:
    """Mean cosine similarity of query against each retrieved chunk."""
    if not retrieved_chunks:
        return 0.0
    scores = [cosine_similarity_texts(query, c["text"]) for c in retrieved_chunks]
    return round(float(np.mean(scores)), 4)


# ─────────────────────────────────────────────────────────────
# Metric 5: Answer Relevance (answer vs query)
# ─────────────────────────────────────────────────────────────

def answer_relevance_score(query: str, answer: str) -> float:
    return round(cosine_similarity_texts(query, answer), 4)


# ─────────────────────────────────────────────────────────────
# Metric 6: Utility Score (weighted aggregate)
# ─────────────────────────────────────────────────────────────

WEIGHTS = {
    "token_f1": 0.25,
    "faithfulness": 0.30,
    "context_relevance": 0.20,
    "answer_relevance": 0.15,
    "accuracy": 0.10,
}


def utility_score(metrics: dict[str, float]) -> float:
    score = 0.0
    for k, w in WEIGHTS.items():
        score += w * metrics.get(k, 0.0)
    return round(score, 4)


# ─────────────────────────────────────────────────────────────
# Evaluate a single RAG result
# ─────────────────────────────────────────────────────────────

def evaluate_single(result: dict, ground_truth: str) -> dict[str, float]:
    answer = result["answer"]
    context = result.get("context", "")
    retrieved = result.get("retrieved_chunks", [])
    query = result["query"]

    acc = accuracy_score(answer, ground_truth)
    tf1 = token_f1(answer, ground_truth)
    faith = faithfulness_score(answer, context)
    ctx_rel = context_relevance_score(query, retrieved)
    ans_rel = answer_relevance_score(query, answer)

    metrics = {
        "accuracy": acc,
        "token_f1": tf1["f1"],
        "token_precision": tf1["precision"],
        "token_recall": tf1["recall"],
        "faithfulness": faith,
        "context_relevance": ctx_rel,
        "answer_relevance": ans_rel,
    }
    metrics["utility_score"] = utility_score(metrics)
    return metrics


# ─────────────────────────────────────────────────────────────
# Full evaluation run over QA pairs
# ─────────────────────────────────────────────────────────────

def run_evaluation(pipeline, qa_pairs: list[dict]) -> list[dict]:
    """
    Run pipeline on all QA pairs and collect per-question metrics.
    Returns list of result dicts.
    """
    records = []
    for i, qa in enumerate(qa_pairs):
        question = qa["question"]
        ground_truth = qa["answer"]
        logger.info(f"  [{i+1}/{len(qa_pairs)}] Q: {question[:70]}")

        result = pipeline.answer(question)
        metrics = evaluate_single(result, ground_truth)

        records.append({
            "id": i + 1,
            "doc_id": qa.get("doc_id", ""),
            "question": question,
            "ground_truth": ground_truth,
            "predicted_answer": result["answer"],
            "latency_s": result["latency_s"],
            **metrics,
            "top_chunk_id": result["retrieved_chunks"][0]["chunk_id"] if result["retrieved_chunks"] else "",
            "top_similarity": result["retrieved_chunks"][0]["similarity_score"] if result["retrieved_chunks"] else 0.0,
        })

    return records


def aggregate_metrics(records: list[dict]) -> dict[str, float]:
    """Compute mean of all numeric metrics across records."""
    numeric_keys = [
        "accuracy", "token_f1", "token_precision", "token_recall",
        "faithfulness", "context_relevance", "answer_relevance", "utility_score"
    ]
    agg = {}
    for k in numeric_keys:
        vals = [r[k] for r in records if k in r]
        agg[k] = round(float(np.mean(vals)), 4) if vals else 0.0
    return agg


def print_evaluation_table(records: list[dict]):
    agg = aggregate_metrics(records)
    header = f"{'#':>3} {'F1':>6} {'Faith':>6} {'CtxRel':>7} {'AnsRel':>7} {'Util':>6}  Question"
    print("\n" + "=" * 90)
    print("EVALUATION RESULTS TABLE")
    print("=" * 90)
    print(header)
    print("-" * 90)
    for r in records:
        print(f"{r['id']:>3} {r['token_f1']:>6.3f} {r['faithfulness']:>6.3f} "
              f"{r['context_relevance']:>7.3f} {r['answer_relevance']:>7.3f} "
              f"{r['utility_score']:>6.3f}  {r['question'][:55]}")
    print("-" * 90)
    print(f"{'AVG':>3} {agg['token_f1']:>6.3f} {agg['faithfulness']:>6.3f} "
          f"{agg['context_relevance']:>7.3f} {agg['answer_relevance']:>7.3f} "
          f"{agg['utility_score']:>6.3f}  ← AGGREGATE")
    print("=" * 90)
    return agg


if __name__ == "__main__":
    # Unit tests
    pred = "Pre-existing diseases are covered after a 36-month waiting period."
    gt = "Pre-existing diseases are covered after a 36-month waiting period from the policy inception date."
    print("Accuracy :", accuracy_score(pred, gt))
    print("F1 :", token_f1(pred, gt))
    print("Faith:", faithfulness_score(pred, "Pre-existing diseases require 36 months before coverage starts under the HealthShield policy."))
