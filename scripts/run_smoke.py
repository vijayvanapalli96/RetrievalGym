from __future__ import annotations

import subprocess
import sys


def main() -> None:
    command = [
        sys.executable,
        "-m",
        "retrievalgym",
        "--max-queries",
        "25",
        "--skip-reranker",
        "--artifacts",
        "artifacts/smoke",
    ]
    print("Running RetrievalGym smoke test...")
    print(" ".join(command))
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()

