#!/usr/bin/env python3
"""Convert a CAFT encoder checkpoint to safetensors."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from caft.encoder import load_checkpoint_state


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    state = load_checkpoint_state(args.checkpoint)
    tensors = {
        key: value.detach().cpu().contiguous() for key, value in state.items() if isinstance(value, torch.Tensor)
    }
    from safetensors.torch import save_file

    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.output))
    print(f"Saved {len(tensors)} tensors to {args.output}")


if __name__ == "__main__":
    main()
