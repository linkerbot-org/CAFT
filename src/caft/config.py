"""Configuration builders for CAFT/FTP-1 post-training."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

from caft.tasks import TASKS
from caft.tasks import TaskSpec
from openpi.training.config import get_config
from openpi.training.optimizer import CosineDecaySchedule


def _shape(value: Any) -> list[int]:
    dims = []
    while isinstance(value, list):
        dims.append(len(value))
        value = value[0] if value else None
    return dims


def load_policy_stats(path: str | Path) -> tuple[list, list]:
    """Load per-task tactile normalization statistics used by the FTP-1 policy."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Policy normalization statistics not found: {path}")
    data = json.loads(path.read_text())
    tactile = data.get("params", {}).get("tactile", {})
    candidates = [key for key in tactile if key.endswith("_matrix_9_8_3")]
    if len(candidates) != 1:
        raise ValueError(f"Expected one 9x8x3 tactile normalization entry in {path}, got {candidates}")
    entry = tactile[candidates[0]]
    mean, std = entry["mean"], entry["std"]
    if _shape(mean) != [9, 8, 3] or _shape(std) != [9, 8, 3]:
        raise ValueError(f"Unexpected policy normalization shape in {path}: mean={_shape(mean)}, std={_shape(std)}")
    return mean, std


def load_caft_encoder_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"CAFT encoder config not found: {path}")
    return json.loads(path.read_text())


def resolve_dataset_config(
    source_path: str | Path,
    data_root: str | Path,
    output_path: str | Path,
) -> Path:
    """Resolve relative dataset paths against data_root and write a runtime config."""
    source_path = Path(source_path)
    data_root = Path(data_root).resolve()
    output_path = Path(output_path)
    config = json.loads(source_path.read_text())
    for entry in config.get("datasets", []):
        path = Path(entry["path"]).expanduser()
        if not path.is_absolute():
            path = data_root / path
        entry["path"] = str(path.resolve())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    tmp.write_text(json.dumps(config, indent=2) + "\n")
    tmp.replace(output_path)
    return output_path


def build_train_config(
    *,
    task: str,
    dataset_config_path: str | Path,
    assets_base_dir: str | Path,
    checkpoint_base_dir: str | Path,
    base_policy_checkpoint: str | Path | None,
    coordinate_grid_path: str | Path,
    caft_encoder_config_path: str | Path,
    exp_name: str,
    num_train_steps: int = 20_000,
    batch_size: int = 64,
    num_workers: int = 4,
    val_num_workers: int = 2,
    overwrite: bool = False,
    resume: bool = False,
    wandb_enabled: bool = False,
):
    """Build the canonical FTP-1 + CAFT post-training configuration."""
    if task not in TASKS:
        raise ValueError(f"Unsupported task {task!r}; expected one of {sorted(TASKS)}")
    spec: TaskSpec = TASKS[task]
    repo_id = f"caft_{task}"
    assets_base_dir = Path(assets_base_dir)
    checkpoint_base_dir = Path(checkpoint_base_dir)
    dataset_config_path = Path(dataset_config_path)
    coordinate_grid_path = Path(coordinate_grid_path)
    if not dataset_config_path.is_file():
        raise FileNotFoundError(dataset_config_path)
    if spec.domain not in dataset_config_path.read_text():
        raise ValueError(f"Dataset config {dataset_config_path} does not include domain {spec.domain}")
    if not coordinate_grid_path.is_file():
        raise FileNotFoundError(coordinate_grid_path)

    policy_stats_path = assets_base_dir / "ftp1" / repo_id / spec.domain / "independent_norm_stats_all_t0_zscore.json"
    policy_mean, policy_scale = load_policy_stats(policy_stats_path)
    encoder_cfg = load_caft_encoder_config(caft_encoder_config_path)
    architecture = encoder_cfg["architecture"]
    normalization = encoder_cfg["normalization"]

    base = get_config("ftp1")
    tokenizer_config = dataclasses.replace(
        base.model.tactile_tokenizer_config,
        fourier_dim=int(architecture["fourier_dim"]),
        cnn_num_layers=int(architecture["cnn_num_layers"]),
        matrix_encoder_type=str(architecture["matrix_encoder_type"]),
        matrix_encoder_history=int(architecture["matrix_encoder_history"]),
        load_t3_pretrained_checkpoint=False,
        shared4x4_input_normalization={
            "policy_mean": policy_mean,
            "policy_scale": policy_scale,
            "pretrain_mean": normalization["pretrain_mean"],
            "pretrain_scale": normalization["pretrain_scale"],
        },
        matrix_coordinate_concat=bool(architecture["matrix_coordinate_concat"]),
        matrix_coordinate_grid_path=str(coordinate_grid_path.resolve()),
        matrix_coordinate_encoding=str(architecture["matrix_coordinate_encoding"]),
        matrix_coordinate_length_scale_m=float(architecture["matrix_coordinate_length_scale_m"]),
        matrix_coordinate_max_frequency=float(architecture["matrix_coordinate_max_frequency"]),
        matrix_coordinate_center=architecture.get("matrix_coordinate_center"),
        matrix_coordinate_mask_channel=bool(architecture["matrix_coordinate_mask_channel"]),
        matrix_token_address_encoding=bool(architecture["matrix_token_address_encoding"]),
        matrix_token_address_scale=float(architecture["matrix_token_address_scale"]),
        matrix_token_address_max_frequency=float(architecture["matrix_token_address_max_frequency"]),
        tactile_component_identity_embedding=bool(architecture["tactile_component_identity_embedding"]),
    )
    model = dataclasses.replace(
        base.model,
        state_input_mode=str(architecture["state_input_mode"]),
        tactile_expert_variant=str(architecture["tactile_expert_variant"]),
        assets_dir=str(assets_base_dir.resolve()),
        tactile_input_config_file="",
        disable_history=False,
        foretac_enabled=False,
        foretac_condition_action=False,
        foretac_condition_action_latent=False,
        tactile_tokenizer_config=tokenizer_config,
    )
    config = dataclasses.replace(
        base,
        repo_id=repo_id,
        exp_name=exp_name,
        dataset_config_path=str(dataset_config_path.resolve()),
        assets_base_dir=str(assets_base_dir.resolve()),
        checkpoint_base_dir=str(checkpoint_base_dir.resolve()),
        pytorch_weight_path=None if base_policy_checkpoint is None else str(Path(base_policy_checkpoint).resolve()),
        allow_partial_load=True,
        disable_history=False,
        batch_size=int(batch_size),
        gradient_accumulation_steps=1,
        num_train_steps=int(num_train_steps),
        tactile_down_sample_steps=list(architecture["tactile_down_sample_steps"]),
        image_down_sample_steps=[],
        state_down_sample_steps=[],
        action_down_sample_steps=1,
        action_start_offset=0,
        action_joint_rep="mix",
        norm_type="zscore",
        independent_norm_mode="all",
        norm_time_dim=False,
        use_val_dataset=True,
        val_ratio=0.1,
        create_train_val_split=False,
        num_workers=int(num_workers),
        val_num_workers=int(val_num_workers),
        log_interval=10,
        val_interval=2_000,
        save_interval=1_000,
        keep_period=10_000,
        checkpoint_retention=1,
        wandb_enabled=bool(wandb_enabled),
        check_norm_params_snapshot=False,
        use_torch_compile=False,
        gradient_checkpointing_enable=True,
        pytorch_training_precision="bfloat16",
        lr_schedule=CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=5e-5,
            decay_steps=int(num_train_steps),
            decay_lr=5e-6,
        ),
        resume=bool(resume),
        overwrite=bool(overwrite),
        model=model,
    )
    config.finalize_config()
    return config


def build_norm_stats_config(
    *,
    task: str,
    dataset_config_path: str | Path,
    assets_base_dir: str | Path,
    checkpoint_base_dir: str | Path,
    num_workers: int = 12,
    batch_size: int = 256,
    norm_batch_size: int = 64,
    create_train_val_split: bool = True,
):
    """Build the minimal FTP-1 config used to compute normalization statistics."""
    if task not in TASKS:
        raise ValueError(f"Unsupported task {task!r}; expected one of {sorted(TASKS)}")
    base = get_config("ftp1")
    model = dataclasses.replace(
        base.model,
        state_input_mode="adarms",
        disable_history=False,
        foretac_enabled=False,
        foretac_condition_action=False,
        foretac_condition_action_latent=False,
        tactile_tokenizer_config=dataclasses.replace(
            base.model.tactile_tokenizer_config,
            matrix_encoder_type="fourier_cnn_shared4x4_temporal_transformer",
            matrix_encoder_history=9,
            load_t3_pretrained_checkpoint=False,
        ),
    )
    config = dataclasses.replace(
        base,
        repo_id=f"caft_{task}",
        exp_name=f"{task}-norm",
        dataset_config_path=str(Path(dataset_config_path).resolve()),
        assets_base_dir=str(Path(assets_base_dir).resolve()),
        checkpoint_base_dir=str(Path(checkpoint_base_dir).resolve()),
        disable_history=False,
        batch_size=int(batch_size),
        num_train_steps=20_000,
        tactile_down_sample_steps=[3, 7, 11, 15, 19, 23, 27, 31],
        image_down_sample_steps=[],
        state_down_sample_steps=[],
        action_down_sample_steps=1,
        action_joint_rep="mix",
        norm_type="zscore",
        independent_norm_mode="all",
        norm_time_dim=False,
        norm_batch_size=int(norm_batch_size),
        norm_num_workers=int(num_workers),
        use_val_dataset=True,
        val_ratio=0.1,
        create_train_val_split=bool(create_train_val_split),
        num_workers=int(num_workers),
        wandb_enabled=False,
        use_torch_compile=False,
        pytorch_training_precision="bfloat16",
        model=model,
    )
    config.finalize_config()
    return config
