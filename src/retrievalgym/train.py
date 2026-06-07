from __future__ import annotations

from pathlib import Path
from typing import Sequence

from retrievalgym.data import Document, Query


def finetune_embedding_model(
    documents: Sequence[Document],
    queries: Sequence[Query],
    qrels: dict[str, dict[str, int]],
    hard_negatives: dict[str, list[str]],
    base_model: str = "BAAI/bge-small-en-v1.5",
    output_dir: str | Path = "artifacts/models/bge-scifact-hardneg",
    epochs: int = 1,
    batch_size: int = 16,
) -> Path:
    from sentence_transformers import InputExample, SentenceTransformer, losses
    from torch.utils.data import DataLoader

    doc_by_id = {doc.doc_id: doc for doc in documents}
    query_by_id = {query.query_id: query for query in queries}
    examples: list[InputExample] = []
    for qid, relevant in qrels.items():
        query = query_by_id.get(qid)
        if not query:
            continue
        negatives = [doc_by_id[doc_id] for doc_id in hard_negatives.get(qid, []) if doc_id in doc_by_id]
        if not negatives:
            continue
        for positive_id in relevant:
            positive = doc_by_id.get(positive_id)
            if positive:
                examples.append(InputExample(texts=[query.text, positive.searchable_text, negatives[0].searchable_text]))

    model = SentenceTransformer(base_model)
    train_loader = DataLoader(examples, shuffle=True, batch_size=batch_size)
    train_loss = losses.TripletLoss(model)
    output_path = Path(output_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.fit(train_objectives=[(train_loader, train_loss)], epochs=epochs, warmup_steps=10)
    model.save(str(output_path))
    return output_path
