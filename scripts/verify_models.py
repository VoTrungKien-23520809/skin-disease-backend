"""Verify the unpacked Derma model bundle with the Python standard library."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regression", action="store_true", help="Also verify test fixtures")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "model_manifest.json").read_text(encoding="utf-8"))
    failures = []
    checked = 0
    for name, expected in manifest.items():
        if not args.regression and name.startswith("checkpoints/regression/"):
            continue
        try:
            with (ROOT / name).open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
        except OSError as exc:
            failures.append(f"{name}: {exc.strerror}")
            continue
        if actual != expected:
            failures.append(f"{name}: SHA-256 mismatch")
        checked += 1
    if failures:
        raise SystemExit("\n".join(failures) + "\nSee README.md for bundle setup.")
    print(f"Verified {checked} files against model_manifest.json.")


if __name__ == "__main__":
    main()
