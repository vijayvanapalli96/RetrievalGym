from __future__ import annotations

import subprocess
import sys


STEPS = [
    ("smoke test", [sys.executable, "scripts/run_smoke.py"]),
    ("main retrieval experiment", [sys.executable, "scripts/run_main.py"]),
    ("hard-negative fine-tuning experiment", [sys.executable, "scripts/run_finetune.py"]),
    ("results summary", [sys.executable, "scripts/show_results.py"]),
]


def main() -> None:
    print("Starting RetrievalGym overnight run.")
    for name, command in STEPS:
        print(f"\n=== {name} ===")
        print(" ".join(command))
        subprocess.run(command, check=True)
    print("\nOvernight run complete.")


if __name__ == "__main__":
    main()

