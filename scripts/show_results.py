from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def main() -> None:
    artifacts = Path("artifacts")
    if not artifacts.exists():
        print("No artifacts directory found yet. Run a smoke or overnight script first.")
        return

    metric_files = sorted(artifacts.glob("*/metrics.csv"))
    summary_files = sorted(artifacts.glob("*/summary.json"))

    if not metric_files:
        print("No metrics.csv files found yet.")
    for path in metric_files:
        print(f"\n=== {path} ===")
        print(pd.read_csv(path).to_string(index=False))

    for path in summary_files:
        print(f"\n=== {path} ===")
        print(json.dumps(json.loads(path.read_text(encoding="utf-8")), indent=2))


if __name__ == "__main__":
    main()

