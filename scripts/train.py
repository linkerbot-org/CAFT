#!/usr/bin/env python3
"""Post-train an FTP-1 policy with a CAFT encoder on one UniVTAC task."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from filelock import FileLock

from caft.config import build_train_config
from caft.config import resolve_dataset_config
from caft.encoder import extract_coordinate_grid
from caft.encoder import initialize_caft_encoder
from caft.tasks import TASKS
from scripts import train_ftp1_pytorch as trainer
from scripts.distributed import init_logging


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str) + "\n")
    tmp.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=sorted(TASKS))
    parser.add_argument(
        "--data-root", required=True, type=Path, help="Root containing <task>/zarr_force and <task>/assets"
    )
    parser.add_argument(
        "--dataset-config", type=Path, default=None, help="Dataset JSON; defaults to configs/datasets/<task>.json"
    )
    parser.add_argument("--output-dir", required=True, type=Path, help="Checkpoint base directory")
    parser.add_argument("--exp-name", default=None, help="Checkpoint name; defaults to <task>-caft")
    parser.add_argument(
        "--base-policy", type=Path, default=None, help="FTP-1 policy checkpoint used for initialization"
    )
    parser.add_argument("--caft-encoder", type=Path, default=None, help="Pretrained CAFT encoder checkpoint")
    parser.add_argument("--caft-config", type=Path, default=REPO_ROOT / "configs" / "caft_encoder.json")
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--val-num-workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    init_logging()

    task = TASKS[args.task]
    exp_name = args.exp_name or f"{args.task}-caft"
    data_root = args.data_root.expanduser().resolve()
    task_root = data_root / args.task
    assets_base_dir = task_root / "assets"
    output_dir = args.output_dir.expanduser().resolve()
    runtime_dir = output_dir / exp_name / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)

    dataset_config_path = args.dataset_config or (REPO_ROOT / "configs" / "datasets" / f"{args.task}.json")
    resolved_dataset_path = runtime_dir / "dataset.resolved.json"
    with FileLock(str(resolved_dataset_path) + ".lock"):
        resolve_dataset_config(dataset_config_path, data_root, resolved_dataset_path)

    coordinate_grid_path = runtime_dir / "coordinate_grid.npy"
    if args.resume:
        if not coordinate_grid_path.is_file():
            raise FileNotFoundError(f"Resume requires the runtime coordinate grid: {coordinate_grid_path}")
    else:
        if args.base_policy is None:
            raise ValueError("--base-policy is required unless --resume is set")
        if args.caft_encoder is None:
            raise ValueError("--caft-encoder is required unless --resume is set")
        with FileLock(str(coordinate_grid_path) + ".lock"):
            if not coordinate_grid_path.is_file():
                extract_coordinate_grid(args.caft_encoder, coordinate_grid_path)

    config = build_train_config(
        task=args.task,
        dataset_config_path=resolved_dataset_path,
        assets_base_dir=assets_base_dir,
        checkpoint_base_dir=output_dir,
        base_policy_checkpoint=None if args.resume else args.base_policy,
        coordinate_grid_path=coordinate_grid_path,
        caft_encoder_config_path=args.caft_config,
        exp_name=exp_name,
        num_train_steps=args.steps,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_num_workers=args.val_num_workers,
        overwrite=args.overwrite and not args.resume,
        resume=args.resume,
        wandb_enabled=args.wandb,
    )

    after_weight_load = None
    if not args.resume:

        def _initialize_caft(model) -> None:
            initialize_caft_encoder(model, args.caft_encoder)

        after_weight_load = _initialize_caft

    if int(os.environ.get("RANK", "0")) == 0:
        _write_json(
            runtime_dir / "run_config.json",
            {
                "task": args.task,
                "domain": task.domain,
                "prompt": task.prompt,
                "dataset_root": str(data_root),
                "dataset_config": str(dataset_config_path),
                "assets_base_dir": str(assets_base_dir),
                "checkpoint_base_dir": str(output_dir),
                "caft_encoder": None if args.resume else str(args.caft_encoder),
                "base_policy": None if args.resume else str(args.base_policy),
                "steps": args.steps,
                "batch_size": args.batch_size,
            },
        )

    trainer.train_loop(config, after_weight_load=after_weight_load)


if __name__ == "__main__":
    main()
