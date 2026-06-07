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
        "--artifacts",
        "artifacts/main_200",
    ]
    print("Running RetrievalGym main experiment...")
    print(" ".join(command))
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()

