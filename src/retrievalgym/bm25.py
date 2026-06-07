from __future__ import annotations

import re
from typing import Sequence

from rank_bm25 import BM25Okapi
from tqdm.auto import tqdm

from retrievalgym.data import Document, Query
from retrievalgym.metrics import Run


TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


def bm25_search(documents: Sequence[Document], queries: Sequence[Query], top_k: int = 50) -> Run:
    tokenized_corpus = [tokenize(doc.searchable_text) for doc in documents]
    index = BM25Okapi(tokenized_corpus)
    run: Run = {}
    doc_ids = [doc.doc_id for doc in documents]
    for query in tqdm(queries, desc="BM25"):
        scores = index.get_scores(tokenize(query.text))
        order = scores.argsort()[::-1][:top_k]
        run[query.query_id] = [(doc_ids[idx], float(scores[idx])) for idx in order]
    return run

