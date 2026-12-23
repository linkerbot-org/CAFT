#!/usr/bin/env python3
"""Compute task normalization statistics."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from caft.config import build_norm_stats_config
from caft.config import resolve_dataset_config
from caft.tasks import TASKS
from scripts.compute_norm_stats_runtime import main as compute_main


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=sorted(TASKS))
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--dataset-config", type=Path, default=None)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--norm-batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument("--reuse-train-val-split", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = args.data_root.expanduser().resolve()
    task_root = data_root / args.task
    runtime_dir = args.output_dir.expanduser().resolve() / args.task / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    source_config = args.dataset_config or (REPO_ROOT / "configs" / "datasets" / f"{args.task}.json")
    resolved = resolve_dataset_config(source_config, data_root, runtime_dir / "dataset.resolved.json")

    config = build_norm_stats_config(
        task=args.task,
        dataset_config_path=resolved,
        assets_base_dir=task_root / "assets",
        checkpoint_base_dir=args.output_dir,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        norm_batch_size=args.norm_batch_size,
        create_train_val_split=not args.reuse_train_val_split,
    )
    compute_main(config)


if __name__ == "__main__":
    main()
