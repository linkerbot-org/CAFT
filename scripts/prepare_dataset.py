#!/usr/bin/env python3
"""Stage one UniVTAC task in the CAFT dataset layout."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from caft.tasks import TASKS
from caft.tasks import build_tactile_input_config


def _require_file(path: Path, description: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{description} not found: {path}")
    return path


def _place(source: Path, target: Path, mode: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        os.symlink(source.resolve(), target)
    elif mode == "hardlink":
        os.link(source, target)
    elif mode == "copy":
        shutil.copy2(source, target)
    else:
        raise ValueError(mode)


def _stage_tree(source: Path, target: Path, mode: str) -> None:
    for path in source.rglob("*"):
        relative = path.relative_to(source)
        destination = target / relative
        if path.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
        else:
            _place(path, destination, mode)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=sorted(TASKS))
    parser.add_argument("--zarr-dir", required=True, type=Path, help="Directory containing seed*.zarr episodes")
    parser.add_argument("--norm-stats", required=True, type=Path, help="independent_norm_stats_all_t0_zscore.json")
    parser.add_argument("--train-val-split", required=True, type=Path, help="train_val_split.json")
    parser.add_argument("--share-norm-stats", type=Path, default=None)
    parser.add_argument(
        "--tactile-input-config",
        type=Path,
        default=None,
        help="Optional tactile_input_config.json; defaults to the canonical config for the selected task",
    )
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--mode", choices=("copy", "hardlink", "symlink"), default="hardlink")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec = TASKS[args.task]
    repo_id = f"caft_{args.task}"
    zarr_dir = args.zarr_dir.expanduser().resolve()
    if not zarr_dir.is_dir():
        raise NotADirectoryError(f"Zarr directory not found: {zarr_dir}")
    norm_stats = _require_file(args.norm_stats, "Normalization statistics")
    train_val_split = _require_file(args.train_val_split, "Train/validation split")
    share_norm_stats = (
        _require_file(args.share_norm_stats, "Shared normalization statistics")
        if args.share_norm_stats is not None
        else None
    )
    tactile_input_config = (
        _require_file(args.tactile_input_config, "Tactile input configuration")
        if args.tactile_input_config is not None
        else None
    )

    out_root = args.output_root.expanduser().resolve()
    task_root = out_root / args.task
    if task_root.exists() and any(task_root.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty task directory: {task_root}")

    zarr_output = task_root / "zarr_force"
    _stage_tree(zarr_dir, zarr_output, args.mode)

    asset_root = task_root / "assets" / "ftp1" / repo_id
    norm_dir = asset_root / spec.domain
    norm_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(norm_stats, norm_dir / "independent_norm_stats_all_t0_zscore.json")
    shutil.copy2(train_val_split, norm_dir / "train_val_split.json")

    tactile_target = asset_root / "tactile_input_config.json"
    if tactile_input_config is not None:
        shutil.copy2(tactile_input_config, tactile_target)
    else:
        tactile_target.write_text(json.dumps(build_tactile_input_config(spec), indent=2) + "\n")

    shared_target = asset_root / "share_norm_stats_all_t0_zscore.json"
    if share_norm_stats is not None:
        shutil.copy2(share_norm_stats, shared_target)
    else:
        shared_target.write_text(
            json.dumps(
                {
                    "norm_time_dim": False,
                    "norm_type": "zscore",
                    "params": {},
                    "norm_dim": {},
                    "data_dim": {},
                },
                indent=2,
            )
            + "\n"
        )

    print(f"Prepared task {args.task} under {task_root}")


if __name__ == "__main__":
    main()
