"""Download the private model bundle to checkpoints/ when a hosted server starts.

SKIN_MODEL_REPO names a private Hugging Face model repository holding the same files as the local
checkpoints/ directory. HF_TOKEN must be a read-only token, set as a secret and never committed.
"""

import os
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    repo = os.getenv("SKIN_MODEL_REPO", "").strip()
    if not repo:
        print("SKIN_MODEL_REPO is not set. Using the local checkpoints/ directory.")
        return
    snapshot_download(
        repo, local_dir=ROOT / "checkpoints", ignore_patterns=["regression/*", "README.md"]
    )


if __name__ == "__main__":
    main()
