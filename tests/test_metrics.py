from retrievalgym.metrics import evaluate, mrr_at_k, ndcg_at_k, recall_at_k


def test_metrics_reward_relevant_doc_at_rank_two() -> None:
    run = {"q1": [("d2", 2.0), ("d1", 1.0)]}
    qrels = {"q1": {"d1": 1}}

    assert recall_at_k(run, qrels, 1) == 0.0
    assert recall_at_k(run, qrels, 2) == 1.0
    assert mrr_at_k(run, qrels, 10) == 0.5
    assert round(ndcg_at_k(run, qrels, 10), 4) == 0.6309
    assert set(evaluate(run, qrels)) == {"Recall@10", "nDCG@10", "MRR@10"}

