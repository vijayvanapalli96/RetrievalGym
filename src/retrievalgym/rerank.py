from __future__ import annotations

from typing import Mapping, Sequence

from tqdm.auto import tqdm

from retrievalgym.data import Document, Query
from retrievalgym.metrics import Run


def rerank_with_bge(
    documents: Sequence[Document],
    queries: Sequence[Query],
    candidate_run: Run,
    model_name: str = "BAAI/bge-reranker-v2-m3",
    top_k: int = 10,
) -> Run:
    from FlagEmbedding import FlagReranker

    doc_by_id: Mapping[str, Document] = {doc.doc_id: doc for doc in documents}
    reranker = FlagReranker(model_name, use_fp16=True)
    reranked: Run = {}

    for query in tqdm(queries, desc="Rerank"):
        candidates = candidate_run.get(query.query_id, [])
        pairs = [
            [query.text, doc_by_id[doc_id].searchable_text]
            for doc_id, _ in candidates
            if doc_id in doc_by_id
        ]
        doc_ids = [doc_id for doc_id, _ in candidates if doc_id in doc_by_id]
        if not pairs:
            reranked[query.query_id] = []
            continue
        scores = reranker.compute_score(pairs, normalize=True)
        if isinstance(scores, float):
            scores = [scores]
        reranked[query.query_id] = sorted(
            zip(doc_ids, [float(score) for score in scores], strict=True),
            key=lambda item: item[1],
            reverse=True,
        )[:top_k]
    return reranked
