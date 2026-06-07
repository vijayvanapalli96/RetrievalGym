from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import ir_datasets


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str

    @property
    def searchable_text(self) -> str:
        return f"{self.title}\n{self.text}".strip()


@dataclass(frozen=True)
class Query:
    query_id: str
    text: str


@dataclass(frozen=True)
class ScifactDataset:
    documents: list[Document]
    queries: list[Query]
    qrels: dict[str, dict[str, int]]


def load_scifact(split: str = "test", max_queries: int | None = None) -> ScifactDataset:
    """Load BEIR SciFact through ir_datasets.

    The BEIR SciFact test split is compact enough for fast Colab iteration while
    still giving real relevance labels for retrieval metrics.
    """
    dataset = ir_datasets.load(f"beir/scifact/{split}")
    documents = [
        Document(doc_id=doc.doc_id, title=getattr(doc, "title", ""), text=doc.text)
        for doc in dataset.docs_iter()
    ]

    qrels: dict[str, dict[str, int]] = {}
    for qrel in dataset.qrels_iter():
        if qrel.relevance > 0:
            qrels.setdefault(qrel.query_id, {})[qrel.doc_id] = int(qrel.relevance)

    queries: list[Query] = []
    for query in dataset.queries_iter():
        if query.query_id in qrels:
            queries.append(Query(query_id=query.query_id, text=query.text))
        if max_queries and len(queries) >= max_queries:
            break

    allowed_query_ids = {query.query_id for query in queries}
    qrels = {qid: rels for qid, rels in qrels.items() if qid in allowed_query_ids}
    return ScifactDataset(documents=documents, queries=queries, qrels=qrels)


def restrict_qrels(qrels: dict[str, dict[str, int]], query_ids: Iterable[str]) -> dict[str, dict[str, int]]:
    allowed = set(query_ids)
    return {qid: rels for qid, rels in qrels.items() if qid in allowed}

