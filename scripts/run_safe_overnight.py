from __future__ import annotations

import subprocess
import sys


def main() -> None:
    commands = [
        [sys.executable, "scripts/run_smoke.py"],
        [
            sys.executable,
            "-m",
            "retrievalgym",
            "--max-queries",
            "500",
            "--skip-reranker",
            "--finetune",
            "--epochs",
            "1",
            "--artifacts",
            "artifacts/safe_overnight_500",
        ],
        [sys.executable, "scripts/show_results.py"],
    ]
    print("Starting safer overnight run without reranker.")
    for command in commands:
        print("\n" + " ".join(command))
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()

