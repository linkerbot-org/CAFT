#!/usr/bin/env python3
"""Download CAFT models or datasets from Hugging Face."""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="Hugging Face repository id, e.g. org/repo")
    parser.add_argument("--repo-type", choices=("model", "dataset"), default="model")
    parser.add_argument("--local-dir", required=True, type=Path)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--allow-pattern", action="append", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit("Install huggingface_hub first: uv pip install huggingface_hub") from exc

    path = snapshot_download(
        repo_id=args.repo,
        repo_type=args.repo_type,
        revision=args.revision,
        local_dir=str(args.local_dir),
        allow_patterns=args.allow_pattern,
    )
    print(path)


if __name__ == "__main__":
    main()
