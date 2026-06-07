from retrievalgym.reward_env import RetrievalReward


def test_reward_penalizes_verbose_rewrite_and_latency() -> None:
    run = {"q1": [("d1", 1.0)]}
    qrels = {"q1": {"d1": 1}}
    reward = RetrievalReward(max_free_tokens=2, latency_budget_ms=100)

    fast_short = reward.score(run, qrels, ["short query"], latency_ms=50)
    slow_verbose = reward.score(run, qrels, ["this query is much too verbose"], latency_ms=300)

    assert fast_short > slow_verbose

