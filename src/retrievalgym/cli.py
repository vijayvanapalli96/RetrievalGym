from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from retrievalgym.bm25 import bm25_search
from retrievalgym.data import Query, load_scifact
from retrievalgym.dense import dense_search
from retrievalgym.failure import build_failure_report, hard_negatives, heuristic_rewrite, write_jsonl
from retrievalgym.metrics import evaluate
from retrievalgym.rerank import rerank_with_bge
from retrievalgym.reward_env import RetrievalReward
from retrievalgym.train import finetune_embedding_model


def _write_metrics(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


def _metric_row(method: str, metrics: dict[str, float], latency_ms: float) -> dict[str, object]:
    return {"Method": method, **{k: round(v, 4) for k, v in metrics.items()}, "AvgLatencyMs": round(latency_ms, 2)}


def run(args: argparse.Namespace) -> None:
    artifacts = Path(args.artifacts)
    dataset = load_scifact(args.split, args.max_queries)
    rows: list[dict[str, object]] = []

    start = time.perf_counter()
    bm25_run = bm25_search(dataset.documents, dataset.queries, args.candidate_k)
    bm25_latency = (time.perf_counter() - start) * 1000 / max(len(dataset.queries), 1)
    rows.append(_metric_row("BM25", evaluate(bm25_run, dataset.qrels), bm25_latency))

    start = time.perf_counter()
    dense_run = dense_search(
        dataset.documents,
        dataset.queries,
        args.embedding_model,
        args.candidate_k,
        args.batch_size,
        artifacts / "cache",
    )
    dense_latency = (time.perf_counter() - start) * 1000 / max(len(dataset.queries), 1)
    rows.append(_metric_row("BGE baseline", evaluate(dense_run, dataset.qrels), dense_latency))

    best_run = dense_run
    if not args.skip_reranker:
        start = time.perf_counter()
        reranked_run = rerank_with_bge(dataset.documents, dataset.queries, dense_run, args.reranker_model, 10)
        rerank_latency = (time.perf_counter() - start) * 1000 / max(len(dataset.queries), 1)
        rows.append(_metric_row("BGE + reranker", evaluate(reranked_run, dataset.qrels), rerank_latency))
        best_run = reranked_run

    mined = hard_negatives(dense_run, dataset.qrels, args.hard_negatives_per_query)
    (artifacts / "hard_negatives.json").write_text(json.dumps(mined, indent=2), encoding="utf-8")

    if args.finetune:
        tuned_path = finetune_embedding_model(
            dataset.documents,
            dataset.queries,
            dataset.qrels,
            mined,
            args.embedding_model,
            artifacts / "models" / "bge-scifact-hardneg",
            args.epochs,
            args.batch_size,
        )
        start = time.perf_counter()
        tuned_run = dense_search(
            dataset.documents,
            dataset.queries,
            str(tuned_path),
            args.candidate_k,
            args.batch_size,
            artifacts / "cache",
        )
        tuned_latency = (time.perf_counter() - start) * 1000 / max(len(dataset.queries), 1)
        rows.append(_metric_row("Hard-negative tuned", evaluate(tuned_run, dataset.qrels), tuned_latency))
        best_run = tuned_run

    rewritten_queries = [Query(query.query_id, heuristic_rewrite(query.text)) for query in dataset.queries]
    start = time.perf_counter()
    rewrite_run = dense_search(
        dataset.documents,
        rewritten_queries,
        args.embedding_model,
        args.candidate_k,
        args.batch_size,
        artifacts / "cache",
    )
    rewrite_latency = (time.perf_counter() - start) * 1000 / max(len(dataset.queries), 1)
    rows.append(_metric_row("Query rewrite loop", evaluate(rewrite_run, dataset.qrels), rewrite_latency))

    failures = build_failure_report(dataset.queries, dense_run, rewrite_run, dataset.qrels)
    write_jsonl(failures, artifacts / "failure_recovery.jsonl")
    recovery_rate = sum(1 for row in failures if row["recovered"]) / max(len(failures), 1)
    reward = RetrievalReward().score(
        rewrite_run,
        dataset.qrels,
        [query.text for query in rewritten_queries],
        rewrite_latency,
    )
    (artifacts / "summary.json").write_text(
        json.dumps(
            {
                "num_documents": len(dataset.documents),
                "num_queries": len(dataset.queries),
                "failure_count": len(failures),
                "failure_recovery_rate": recovery_rate,
                "retrieval_reward": reward,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    _write_metrics(rows, artifacts / "metrics.csv")
    print(f"\nFailure Recovery Rate: {recovery_rate:.3f}")
    print(f"Retrieval reward: {reward:.3f}")
    print(f"Artifacts written to: {artifacts.resolve()}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RetrievalGym BEIR SciFact pipeline")
    parser.add_argument("--split", default="test", choices=["train", "dev", "test"])
    parser.add_argument("--max-queries", type=int, default=200)
    parser.add_argument("--candidate-k", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--embedding-model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--reranker-model", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--skip-reranker", action="store_true")
    parser.add_argument("--finetune", action="store_true")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--hard-negatives-per-query", type=int, default=5)
    parser.set_defaults(func=run)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

