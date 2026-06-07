from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from retrievalgym.data import Query
from retrievalgym.metrics import Run


def classify_failure(query_text: str, retrieved_doc_ids: list[str], relevant_doc_ids: set[str]) -> str:
    if not retrieved_doc_ids:
        return "empty_retrieval"
    if len(query_text.split()) <= 4:
        return "underspecified_query"
    if relevant_doc_ids.isdisjoint(retrieved_doc_ids[:50]):
        return "semantic_gap"
    return "ranking_error"


def heuristic_rewrite(query_text: str) -> str:
    replacements = {
        "Do ": "",
        "Does ": "",
        "Can ": "",
        "?": "",
    }
    rewritten = query_text.strip()
    for old, new in replacements.items():
        rewritten = rewritten.replace(old, new)
    return f"{rewritten} clinical evidence study findings".strip()


def failed_queries(run: Run, qrels: dict[str, dict[str, int]], k: int = 10) -> set[str]:
    failures = set()
    for qid, relevant in qrels.items():
        retrieved = {doc_id for doc_id, _ in run.get(qid, [])[:k]}
        if retrieved.isdisjoint(relevant):
            failures.add(qid)
    return failures


def build_failure_report(
    queries: Sequence[Query],
    baseline_run: Run,
    recovered_run: Run,
    qrels: dict[str, dict[str, int]],
    k: int = 10,
) -> list[dict[str, object]]:
    query_by_id = {query.query_id: query for query in queries}
    report = []
    for qid in sorted(failed_queries(baseline_run, qrels, k)):
        relevant = set(qrels[qid])
        wrong_docs = [doc_id for doc_id, _ in baseline_run.get(qid, [])[:k] if doc_id not in relevant]
        recovered_docs = {doc_id for doc_id, _ in recovered_run.get(qid, [])[:k]}
        query_text = query_by_id[qid].text
        report.append(
            {
                "query_id": qid,
                "query": query_text,
                "expected_docs": sorted(relevant),
                "retrieved_wrong_docs": wrong_docs,
                "failure_type": classify_failure(query_text, wrong_docs, relevant),
                "generated_rewrite": heuristic_rewrite(query_text),
                "recovered": not recovered_docs.isdisjoint(relevant),
            }
        )
    return report


def hard_negatives(run: Run, qrels: dict[str, dict[str, int]], per_query: int = 5) -> dict[str, list[str]]:
    mined: dict[str, list[str]] = {}
    for qid, ranking in run.items():
        relevant = set(qrels.get(qid, {}))
        negatives = [doc_id for doc_id, _ in ranking if doc_id not in relevant]
        if negatives:
            mined[qid] = negatives[:per_query]
    return mined


def write_jsonl(rows: Sequence[dict[str, object]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

