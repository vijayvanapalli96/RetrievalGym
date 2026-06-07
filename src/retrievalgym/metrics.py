from __future__ import annotations

import math


Run = dict[str, list[tuple[str, float]]]
Qrels = dict[str, dict[str, int]]


def recall_at_k(run: Run, qrels: Qrels, k: int = 10) -> float:
    scores = []
    for qid, relevant in qrels.items():
        if not relevant:
            continue
        retrieved = {doc_id for doc_id, _ in run.get(qid, [])[:k]}
        scores.append(len(retrieved & set(relevant)) / len(relevant))
    return float(sum(scores) / len(scores)) if scores else 0.0


def ndcg_at_k(run: Run, qrels: Qrels, k: int = 10) -> float:
    scores = []
    for qid, relevant in qrels.items():
        ranking = run.get(qid, [])[:k]
        dcg = 0.0
        for idx, (doc_id, _) in enumerate(ranking, start=1):
            gain = relevant.get(doc_id, 0)
            if gain:
                dcg += gain / math.log2(idx + 1)
        ideal_gains = sorted(relevant.values(), reverse=True)[:k]
        idcg = sum(gain / math.log2(idx + 1) for idx, gain in enumerate(ideal_gains, start=1))
        scores.append(dcg / idcg if idcg else 0.0)
    return float(sum(scores) / len(scores)) if scores else 0.0


def mrr_at_k(run: Run, qrels: Qrels, k: int = 10) -> float:
    reciprocal_ranks = []
    for qid, relevant in qrels.items():
        rr = 0.0
        for idx, (doc_id, _) in enumerate(run.get(qid, [])[:k], start=1):
            if doc_id in relevant:
                rr = 1.0 / idx
                break
        reciprocal_ranks.append(rr)
    return float(sum(reciprocal_ranks) / len(reciprocal_ranks)) if reciprocal_ranks else 0.0


def evaluate(run: Run, qrels: Qrels, k: int = 10) -> dict[str, float]:
    return {
        f"Recall@{k}": recall_at_k(run, qrels, k),
        f"nDCG@{k}": ndcg_at_k(run, qrels, k),
        f"MRR@{k}": mrr_at_k(run, qrels, k),
    }

