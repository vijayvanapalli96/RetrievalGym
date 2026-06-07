from __future__ import annotations

from dataclasses import dataclass

from retrievalgym.metrics import Run, Qrels, ndcg_at_k, recall_at_k


@dataclass(frozen=True)
class RetrievalReward:
    ndcg_weight: float = 0.5
    recall_weight: float = 0.3
    query_length_weight: float = 0.1
    latency_weight: float = 0.1
    max_free_tokens: int = 16
    latency_budget_ms: float = 250.0

    def score(self, run: Run, qrels: Qrels, rewritten_queries: list[str], latency_ms: float) -> float:
        ndcg = ndcg_at_k(run, qrels, 10)
        recall = recall_at_k(run, qrels, 5)
        avg_len = sum(len(query.split()) for query in rewritten_queries) / max(len(rewritten_queries), 1)
        length_penalty = max(0.0, (avg_len - self.max_free_tokens) / self.max_free_tokens)
        latency_penalty = max(0.0, latency_ms / self.latency_budget_ms - 1.0)
        return (
            self.ndcg_weight * ndcg
            + self.recall_weight * recall
            - self.query_length_weight * length_penalty
            - self.latency_weight * latency_penalty
        )

