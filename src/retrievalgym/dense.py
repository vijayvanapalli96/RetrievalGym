from __future__ import annotations

from pathlib import Path
from typing import Sequence

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm

from retrievalgym.data import Document, Query
from retrievalgym.metrics import Run


def _cache_path(cache_dir: Path, model_name: str) -> Path:
    safe_name = model_name.replace("/", "__")
    return cache_dir / f"{safe_name}_scifact_doc_embeddings.npy"


def dense_search(
    documents: Sequence[Document],
    queries: Sequence[Query],
    model_name: str = "BAAI/bge-small-en-v1.5",
    top_k: int = 50,
    batch_size: int = 64,
    cache_dir: str | Path = "artifacts/cache",
) -> Run:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(model_name)

    cache_file = _cache_path(cache_dir, model_name)
    if cache_file.exists():
        doc_embeddings = np.load(cache_file)
    else:
        doc_embeddings = model.encode(
            [doc.searchable_text for doc in documents],
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        ).astype("float32")
        np.save(cache_file, doc_embeddings)

    index = faiss.IndexFlatIP(doc_embeddings.shape[1])
    index.add(doc_embeddings)
    doc_ids = [doc.doc_id for doc in documents]

    run: Run = {}
    for start in tqdm(range(0, len(queries), batch_size), desc="Dense"):
        batch = queries[start : start + batch_size]
        query_embeddings = model.encode(
            [query.text for query in batch],
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")
        scores, indices = index.search(query_embeddings, top_k)
        for query, query_scores, query_indices in zip(batch, scores, indices, strict=True):
            run[query.query_id] = [
                (doc_ids[int(idx)], float(score))
                for score, idx in zip(query_scores, query_indices, strict=True)
                if idx >= 0
            ]
    return run

