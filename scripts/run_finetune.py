from __future__ import annotations

import subprocess
import sys


def main() -> None:
    command = [
        sys.executable,
        "-m",
        "retrievalgym",
        "--max-queries",
        "200",
        "--finetune",
        "--epochs",
        "1",
        "--artifacts",
        "artifacts/finetune_200",
    ]
    print("Running RetrievalGym hard-negative fine-tuning experiment...")
    print(" ".join(command))
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()

