# RetrievalGym

RetrievalGym is a self-improving retrieval evaluation and training loop for BEIR SciFact. It is built for a local Codex + GitHub + Google Colab workflow:

1. Edit project files locally.
2. Commit and push to GitHub.
3. Clone or pull the repo in Colab.
4. Run GPU/runtime experiments in Colab.
5. Paste Colab errors or logs back into Codex for debugging.

The first target dataset is BEIR SciFact. The MVP evaluates BM25, BGE dense retrieval, BGE reranking, hard-negative fine-tuning, and a query rewrite recovery loop.

## Project Shape

```text
src/retrievalgym/
  bm25.py          Sparse BM25 baseline
  dense.py         BGE + FAISS dense retrieval
  rerank.py        BGE reranker over dense top-k
  failure.py       Failure mining, hard negatives, rewrite reports
  reward_env.py    GRPO-ready retrieval reward function
  train.py         Light hard-negative embedding fine-tuning
  cli.py           Main command-line pipeline
tests/             Lightweight unit tests
notebooks/         Minimal Colab bootstrap notebook
```

## Expected Metrics Table

After a run, `artifacts/metrics.csv` will contain:

| Method | Recall@10 | nDCG@10 | MRR@10 |
|---|---:|---:|---:|
| BM25 | 0.xx | 0.xx | 0.xx |
| BGE baseline | 0.xx | 0.xx | 0.xx |
| BGE + reranker | 0.xx | 0.xx | 0.xx |
| Hard-negative tuned | 0.xx | 0.xx | 0.xx |
| Query rewrite loop | 0.xx | 0.xx | 0.xx |

The run also writes:

- `artifacts/failure_recovery.jsonl`
- `artifacts/hard_negatives.json`
- `artifacts/summary.json`
- `artifacts/metrics.csv`

Each failure report row has the SID-facing recovery-loop shape:

```json
{
  "query_id": "123",
  "query": "Do statins reduce cardiovascular risk?",
  "expected_docs": ["doc_123"],
  "retrieved_wrong_docs": ["doc_456", "doc_789"],
  "failure_type": "semantic_gap",
  "generated_rewrite": "statins reduce cardiovascular risk clinical evidence study findings",
  "recovered": true
}
```

## Local Setup

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest
```

Fast smoke run without reranker:

```bash
python -m retrievalgym --max-queries 25 --skip-reranker
```

Full MVP run:

```bash
python -m retrievalgym --max-queries 200
```

Hard-negative fine-tuning run:

```bash
python -m retrievalgym --max-queries 200 --finetune --epochs 1
```

## Simple Colab Instructions

Use a GPU runtime in Colab:

```text
Runtime -> Change runtime type -> GPU
```

Then run this one setup cell:

```python
REPO_URL = "https://github.com/vijayvanapalli96/RetrievalGym.git"
PROJECT_DIR = "/content/RetrievalGym"

import os

if os.path.exists(PROJECT_DIR):
    %cd {PROJECT_DIR}
    !git pull
else:
    !git clone {REPO_URL} {PROJECT_DIR}
    %cd {PROJECT_DIR}

!python -m pip install --upgrade pip
!python -m pip install -r requirements.txt
!python -m pip install -e .
```

Then choose one:

```python
# 1. First test. Run this before anything else.
!python scripts/run_smoke.py
```

```python
# 2. Main experiment.
!python scripts/run_main.py
```

```python
# 3. Overnight experiment: smoke + main + fine-tuning + results summary.
!python scripts/run_overnight.py
```

```python
# 4. Safer overnight experiment if reranker is slow or runs out of memory.
!python scripts/run_safe_overnight.py
```

```python
# 5. Show saved results any time.
!python scripts/show_results.py
```

## What The Scripts Do

| Script | What it runs |
|---|---|
| `scripts/run_smoke.py` | 25 queries, no reranker, quick sanity test |
| `scripts/run_main.py` | 200 queries with BGE dense retrieval and BGE reranker |
| `scripts/run_finetune.py` | 200 queries with one epoch of hard-negative fine-tuning |
| `scripts/run_overnight.py` | smoke, main run, fine-tune run, then result summary |
| `scripts/run_safe_overnight.py` | smoke, then 500-query fine-tune run without reranker |
| `scripts/show_results.py` | prints all saved metrics and summary files |

## Original Minimal Colab Bootstrap Cell

Replace `YOUR_GITHUB_USERNAME` and `RetrievalGym` after the repo is pushed.

```python
REPO_URL = "https://github.com/YOUR_GITHUB_USERNAME/RetrievalGym.git"
PROJECT_DIR = "/content/RetrievalGym"

import os

if os.path.exists(PROJECT_DIR):
    %cd {PROJECT_DIR}
    !git pull
else:
    !git clone {REPO_URL} {PROJECT_DIR}
    %cd {PROJECT_DIR}

!python -m pip install --upgrade pip
!python -m pip install -r requirements.txt
!python -m pip install -e .

!python -m retrievalgym --max-queries 200
```

## What To Run In Colab

Start with a CPU/GPU-light smoke test:

```python
!python -m retrievalgym --max-queries 25 --skip-reranker
```

Then run the main GPU experiment:

```python
!python -m retrievalgym --max-queries 200
```

If that works, run light hard-negative tuning:

```python
!python -m retrievalgym --max-queries 200 --finetune --epochs 1
```

If Colab runs out of memory on the reranker, lower the query count first:

```python
!python -m retrievalgym --max-queries 50
```

Or skip reranking while validating the rest:

```python
!python -m retrievalgym --max-queries 200 --skip-reranker
```

## GRPO-Ready Reward Environment

RetrievalGym does not make GRPO the center of the MVP. Instead, `retrievalgym.reward_env.RetrievalReward` exposes the reward:

```text
reward =
  0.5 * nDCG@10
  + 0.3 * Recall@5
  - 0.1 * query_length_penalty
  - 0.1 * latency_penalty
```

That gives the project a clean path to TRL `GRPOTrainer` later without turning the sprint into a large RL run.

## Scalable Backend Note

The sprint uses FAISS for speed. Qdrant is the natural product-realistic backend once the retrieval loop and metrics are stable.
