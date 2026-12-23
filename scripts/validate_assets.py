#!/usr/bin/env python3
"""Validate downloaded CAFT checkpoints and datasets before running a model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from caft.checkpoint import PRIVATE_PATH_MARKERS
from caft.tasks import TASKS
from caft.tasks import build_tactile_input_config


def _load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def _check_private_paths(root: Path) -> list[str]:
    errors = []
    for path in [root, *root.rglob("*")]:
        if not path.is_file() or path.suffix.lower() not in {".json", ".txt", ".yaml", ".yml", ".md"}:
            continue
        text = path.read_text(errors="ignore")
        markers = [marker for marker in PRIVATE_PATH_MARKERS if marker in text]
        if markers:
            errors.append(f"{path}: contains local path marker(s) {markers}")
    return errors


def validate_configs() -> list[str]:
    errors = []
    encoder = _load_json(REPO_ROOT / "configs" / "caft_encoder.json")
    if len(TASKS) != 6:
        errors.append(f"caft.tasks: expected 6 tasks, found {len(TASKS)}")
    architecture = encoder.get("architecture", {})
    if architecture.get("matrix_encoder_type") != "fourier_cnn_shared4x4_temporal_transformer":
        errors.append("configs/caft_encoder.json: unexpected matrix_encoder_type")
    if architecture.get("matrix_encoder_history") != 9:
        errors.append("configs/caft_encoder.json: expected matrix_encoder_history=9")
    if architecture.get("tactile_down_sample_steps") != [3, 7, 11, 15, 19, 23, 27, 31]:
        errors.append("configs/caft_encoder.json: unexpected tactile_down_sample_steps")
    return errors


def validate_checkpoint(checkpoint_dir: Path, task_name: str) -> list[str]:
    spec = TASKS[task_name]
    errors = []
    required_paths = (
        "model.safetensors",
        "model_config.json",
        "tactile_input_config_file.json",
        "task.json",
        "hpt_tokenizer",
        "normalization/coordinate_grid.npy",
    )
    for relative in required_paths:
        if not (checkpoint_dir / relative).exists():
            errors.append(f"{checkpoint_dir}: missing {relative}")
    if errors:
        return errors

    if (checkpoint_dir / "model.safetensors").stat().st_size == 0:
        errors.append(f"{checkpoint_dir}: model.safetensors is empty")
    if not any((checkpoint_dir / "hpt_tokenizer").glob("*.safetensors")):
        errors.append(f"{checkpoint_dir / 'hpt_tokenizer'}: no tokenizer safetensors found")
    expected_tokenizer = checkpoint_dir / "hpt_tokenizer" / f"{spec.tactile_sensor}_matrix_9_8_3.safetensors"
    if not expected_tokenizer.is_file():
        errors.append(f"{checkpoint_dir}: missing {expected_tokenizer.relative_to(checkpoint_dir)}")
    normalization_dir = checkpoint_dir / "normalization"
    if not any(normalization_dir.glob("share_norm_stats_*.json")):
        errors.append(f"{checkpoint_dir}: missing shared normalization statistics")
    if not any(normalization_dir.rglob("independent_norm_stats_*.json")):
        errors.append(f"{checkpoint_dir}: missing domain normalization statistics")

    model_config = _load_json(checkpoint_dir / "model_config.json")
    tokenizer = model_config.get("tactile_tokenizer_config", {})
    if tokenizer.get("matrix_encoder_type") != "fourier_cnn_shared4x4_temporal_transformer":
        errors.append(f"{checkpoint_dir}: unexpected matrix_encoder_type")
    if tokenizer.get("matrix_encoder_history") != 9:
        errors.append(f"{checkpoint_dir}: expected matrix_encoder_history=9")
    grid_path = str(tokenizer.get("matrix_coordinate_grid_path", ""))
    if Path(grid_path).is_absolute():
        errors.append(f"{checkpoint_dir}: coordinate grid path must be checkpoint-relative")

    tactile_config = _load_json(checkpoint_dir / "tactile_input_config_file.json")
    domain_config = tactile_config.get(spec.domain)
    if not isinstance(domain_config, dict):
        errors.append(f"{checkpoint_dir}: tactile config does not contain domain {spec.domain}")
    else:
        expected = build_tactile_input_config(spec)[spec.domain]
        if domain_config != expected:
            errors.append(f"{checkpoint_dir}: tactile config does not match the CAFT task contract")

    task_config = _load_json(checkpoint_dir / "task.json")
    if task_config.get("task") != task_name or task_config.get("domain") != spec.domain:
        errors.append(f"{checkpoint_dir}: task.json task/domain mismatch")
    if task_config.get("action_joint_rep") != "mix":
        errors.append(f"{checkpoint_dir}: task.json must record action_joint_rep='mix'")

    try:
        grid = np.load(checkpoint_dir / "normalization" / "coordinate_grid.npy")
    except Exception as exc:
        errors.append(f"{checkpoint_dir}: cannot load coordinate_grid.npy: {exc}")
    else:
        if grid.shape not in {(9, 8, 3), (2, 9, 8, 3)} or not np.isfinite(grid).all():
            errors.append(f"{checkpoint_dir}: invalid coordinate_grid shape/values {grid.shape}")

    errors.extend(_check_private_paths(checkpoint_dir))
    return errors


def validate_checkpoint_root(root: Path) -> list[str]:
    errors = []
    for task_name in sorted(TASKS):
        checkpoint_dir = root / task_name
        if not checkpoint_dir.is_dir():
            errors.append(f"{root}: missing task directory {task_name}")
            continue
        errors.extend(validate_checkpoint(checkpoint_dir, task_name))
    return errors


def validate_dataset_root(root: Path) -> list[str]:
    errors = []
    for task_name, spec in sorted(TASKS.items()):
        task_root = root / task_name
        zarr_dir = task_root / "zarr_force"
        if not zarr_dir.is_dir() or not any(zarr_dir.iterdir()):
            errors.append(f"{task_root}: zarr_force directory is missing or empty")
            continue
        asset_root = task_root / "assets" / "ftp1" / f"caft_{task_name}"
        domain_dir = asset_root / spec.domain
        required = (
            asset_root / "share_norm_stats_all_t0_zscore.json",
            asset_root / "tactile_input_config.json",
            domain_dir / "independent_norm_stats_all_t0_zscore.json",
            domain_dir / "train_val_split.json",
        )
        for path in required:
            if not path.is_file():
                errors.append(f"{path}: required dataset asset is missing")
        tactile_path = asset_root / "tactile_input_config.json"
        if tactile_path.is_file():
            actual = _load_json(tactile_path)
            expected = build_tactile_input_config(spec)
            if actual != expected:
                errors.append(f"{tactile_path}: tactile config does not match the CAFT task contract")
    errors.extend(_check_private_paths(root))
    return errors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints-root", type=Path, default=None)
    parser.add_argument("--dataset-root", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    errors = validate_configs()
    if args.checkpoints_root is not None:
        errors.extend(validate_checkpoint_root(args.checkpoints_root.expanduser().resolve()))
    if args.dataset_root is not None:
        errors.extend(validate_dataset_root(args.dataset_root.expanduser().resolve()))
    if errors:
        print("Validation failed:")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)
    print("CAFT asset validation passed")


if __name__ == "__main__":
    main()
