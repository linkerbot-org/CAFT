"""Training configuration for CAFT/FTP-1."""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import difflib
import pathlib
from typing import Any
from typing import Literal

import tyro

import openpi.models.model as _model
import openpi.models.tokenizer as _tokenizer
from openpi.models_pytorch.ftp1_model_config import FTP1_ACTION_HORIZON
from openpi.models_pytorch.ftp1_model_config import FTP1_RESERVED_ACTION_DIM
from openpi.models_pytorch.ftp1_model_config import FTP1_SINGLE_ARM_ACTION_REP_DIM
from openpi.models_pytorch.ftp1_model_config import FTP1_SINGLE_HAND_NUM_TACTILE_AREAS
from openpi.models_pytorch.ftp1_model_config import FTP1ModelConfig
import openpi.training.optimizer as _optimizer
import openpi.transforms as _transforms


@dataclasses.dataclass(frozen=True)
class DataConfig:
    """Data, transform, and normalization settings passed to the PyTorch loader."""

    repo_id: str | None = None
    asset_id: str | None = None
    norm_stats: dict[str, Any] | None = None
    repack_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    data_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    model_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    norm_type: str = "quantile"
    action_sequence_keys: Sequence[str] = ("actions",)
    prompt_from_task: bool = False
    rlds_data_dir: str | None = None
    action_space: Any | None = None
    filter_dict_path: str | None = None


@dataclasses.dataclass(frozen=True)
class MultiZarrDataConfig(DataConfig):
    """Normalization and sampling settings for the UniVTAC Zarr pipeline."""

    assets_dirs: pathlib.Path = pathlib.Path(".")
    dataset_config_path: str = ""
    single_arm_action_rep_dim: int = FTP1_SINGLE_ARM_ACTION_REP_DIM
    single_hand_num_tactile_areas: int = FTP1_SINGLE_HAND_NUM_TACTILE_AREAS
    reserved_action_dim: int = FTP1_RESERVED_ACTION_DIM
    state_down_sample_steps: list[int] = dataclasses.field(default_factory=list)
    image_down_sample_steps: list[int] = dataclasses.field(default_factory=list)
    tactile_down_sample_steps: list[int] = dataclasses.field(default_factory=list)
    tactile_history_offsets_s: list[float] = dataclasses.field(default_factory=list)
    foretac_history: int = 0
    foretac_horizon: int = 0
    disable_history: bool = True
    action_down_sample_steps: int = 1
    action_start_offset: int = 0
    proprioception_pose_rep: str = "relative"
    action_pose_rep: str = "relative"
    proprioception_joint_rep: str = "abs"
    action_joint_rep: str = "mix"
    use_domain_condition: bool = False
    independent_norm_mode: str = "all"
    norm_time_dim: bool = False
    norm_type: str = "quantile"
    norm_sample_ratio: float = 1.0
    norm_batch_size: int = 32
    norm_num_workers: int = 16
    norm_image_tactile_mode: Literal["channel_wise", "image_norm"] = "channel_wise"
    norm_image_channel_pool_max_size: int = 2_000_000
    norm_image_channel_batch_samples: int = 0
    contact_detection_threshold_k: float = 3.0
    non_tactile_dropout_ratio: float = 0.0
    reuse_norm_repo_id: str = ""
    load_fingertip_wrench: bool = False
    dynamic_tactile_coordinate_dir: str = ""
    task_balanced_sampling: bool = False
    use_val_dataset: bool = True
    val_ratio: float = 0.01
    create_train_val_split: bool = False
    bind_train_val_split_to_dataset_config: bool = False
    seed: int = 42
    holdout_first_n_episodes: int = 0
    grasp_event_table_name: str = ""
    critical_window_oversample_factor: int = 1


@dataclasses.dataclass(frozen=True)
class ModelTransformFactory:
    default_prompt: str | None = None

    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        return _transforms.Group(
            inputs=[
                _transforms.InjectDefaultPrompt(self.default_prompt),
                _transforms.ResizeImages(224, 224),
                _transforms.TokenizePrompt(
                    _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                    discrete_state_input=model_config.discrete_state_input,
                ),
                _transforms.PadStatesAndActions(model_config.action_dim),
            ],
        )


@dataclasses.dataclass(frozen=True)
class TransformMultiZarrTransDataConfig:
    repo_id: str = "caft"
    base_config: MultiZarrDataConfig | None = None

    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> MultiZarrDataConfig:
        base_config = self.base_config or MultiZarrDataConfig()
        return dataclasses.replace(
            base_config,
            repo_id=self.repo_id,
            asset_id=self.repo_id,
            assets_dirs=assets_dirs,
            data_transforms=_transforms.Group(),
            model_transforms=ModelTransformFactory()(model_config),
        )


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    name: tyro.conf.Suppress[str]
    project_name: str = "openpi"
    exp_name: str = ""
    model: _model.BaseModelConfig = dataclasses.field(
        default_factory=lambda: FTP1ModelConfig(action_horizon=FTP1_ACTION_HORIZON)
    )
    pytorch_weight_path: str | None = None
    load_optimizer_from_weight_path: bool = False
    allow_partial_load: bool = False
    reduce_loaded_params_lr_warmup_only: bool = False
    pytorch_training_precision: Literal["bfloat16", "float32"] = "bfloat16"
    use_torch_compile: bool = False
    gradient_checkpointing_enable: bool = True
    lr_schedule: _optimizer.CosineDecaySchedule = dataclasses.field(default_factory=_optimizer.CosineDecaySchedule)
    optimizer: _optimizer.AdamW = dataclasses.field(default_factory=_optimizer.AdamW)
    ema_decay: float | None = 0.99
    data: TransformMultiZarrTransDataConfig = dataclasses.field(default_factory=TransformMultiZarrTransDataConfig)
    assets_base_dir: str = "./assets"
    checkpoint_base_dir: str = "./checkpoints"
    seed: int = 42
    batch_size: int = 32
    gradient_accumulation_steps: int = 1
    num_workers: int = 2
    val_num_workers: int | None = 2
    num_train_steps: int = 30_000
    log_interval: int = 100
    domain_grad_probe_interval: int = 0
    val_interval: int = 1_000
    save_interval: int = 1_000
    keep_period: int | None = 5_000
    checkpoint_retention: int = 1
    overwrite: bool = False
    resume: bool = False
    wandb_enabled: bool = True
    policy_metadata: dict[str, Any] | None = None
    use_val_dataset: bool = False
    val_ratio: float = 0.01
    create_train_val_split: bool = False
    fsdp_devices: int = 1

    @property
    def assets_dirs(self) -> pathlib.Path:
        return (pathlib.Path(self.assets_base_dir) / self.name).resolve()

    @property
    def checkpoint_dir(self) -> pathlib.Path:
        if not self.exp_name:
            raise ValueError("--exp_name must be set")
        return (pathlib.Path(self.checkpoint_base_dir) / self.name / self.exp_name).resolve()

    def __post_init__(self) -> None:
        if self.resume and self.overwrite:
            raise ValueError("Cannot resume and overwrite at the same time.")
        if self.domain_grad_probe_interval < 0:
            raise ValueError("domain_grad_probe_interval must be >= 0.")
        if self.val_num_workers is None:
            object.__setattr__(self, "val_num_workers", self.num_workers)


@dataclasses.dataclass(frozen=True)
class FTP1TrainConfig(TrainConfig):
    repo_id: str = "caft"
    load_fingertip_wrench: bool = False
    dynamic_tactile_coordinate_dir: str = ""
    task_balanced_sampling: bool = False
    dataset_config_path: str = ""
    check_norm_params_snapshot: bool = True
    single_arm_action_rep_dim: int = FTP1_SINGLE_ARM_ACTION_REP_DIM
    single_hand_num_tactile_areas: int = FTP1_SINGLE_HAND_NUM_TACTILE_AREAS
    reserved_action_dim: int = FTP1_RESERVED_ACTION_DIM
    state_down_sample_steps: list[int] = dataclasses.field(default_factory=list)
    image_down_sample_steps: list[int] = dataclasses.field(default_factory=list)
    tactile_down_sample_steps: list[int] = dataclasses.field(default_factory=list)
    tactile_history_offsets_s: list[float] = dataclasses.field(default_factory=list)
    disable_history: bool = True
    action_down_sample_steps: int = 1
    proprioception_pose_rep: str = "relative"
    action_pose_rep: str = "relative"
    proprioception_joint_rep: str = "abs"
    action_joint_rep: str = "mix"
    use_domain_condition: bool = False
    independent_norm_mode: str = "all"
    norm_time_dim: bool = False
    norm_type: str = "quantile"
    norm_sample_ratio: float = 1.0
    norm_batch_size: int = 32
    norm_num_workers: int = 16
    norm_image_tactile_mode: Literal["channel_wise", "image_norm"] = "channel_wise"
    norm_image_channel_pool_max_size: int = 2_000_000
    norm_image_channel_batch_samples: int = 0
    contact_detection_threshold_k: float = 3.0
    skip_contact_detection: bool = True
    reuse_norm_repo_id: str = ""
    non_tactile_dropout_ratio: float = 0.0
    use_val_dataset: bool = True
    val_ratio: float = 0.01
    data_sample_ratio: float = 1.0
    norm_commit: str = ""
    create_train_val_split: bool = False
    bind_train_val_split_to_dataset_config: bool = False
    seed: int = 42
    holdout_first_n_episodes: int = 0
    grasp_event_table_name: str = ""
    critical_window_oversample_factor: int = 1
    action_start_offset: int = 0
    data: tyro.conf.Suppress[TransformMultiZarrTransDataConfig] = dataclasses.field(init=False)
    lr_decay_till_end: bool = True

    def _build_data_factory(self) -> TransformMultiZarrTransDataConfig:
        return TransformMultiZarrTransDataConfig(
            repo_id=self.repo_id,
            base_config=MultiZarrDataConfig(
                dataset_config_path=self.dataset_config_path,
                single_arm_action_rep_dim=self.single_arm_action_rep_dim,
                single_hand_num_tactile_areas=self.single_hand_num_tactile_areas,
                reserved_action_dim=self.reserved_action_dim,
                state_down_sample_steps=self.state_down_sample_steps,
                image_down_sample_steps=self.image_down_sample_steps,
                tactile_down_sample_steps=self.tactile_down_sample_steps,
                tactile_history_offsets_s=self.tactile_history_offsets_s,
                foretac_history=self.model.foretac_history if self.model.foretac_enabled else 0,
                foretac_horizon=self.model.foretac_horizon if self.model.foretac_enabled else 0,
                disable_history=self.disable_history,
                action_down_sample_steps=self.action_down_sample_steps,
                action_start_offset=self.action_start_offset,
                proprioception_pose_rep=self.proprioception_pose_rep,
                action_pose_rep=self.action_pose_rep,
                proprioception_joint_rep=self.proprioception_joint_rep,
                action_joint_rep=self.action_joint_rep,
                use_domain_condition=self.use_domain_condition,
                independent_norm_mode=self.independent_norm_mode,
                norm_time_dim=self.norm_time_dim,
                norm_type=self.norm_type,
                norm_sample_ratio=self.norm_sample_ratio,
                norm_batch_size=self.norm_batch_size,
                norm_num_workers=self.norm_num_workers,
                norm_image_tactile_mode=self.norm_image_tactile_mode,
                norm_image_channel_pool_max_size=self.norm_image_channel_pool_max_size,
                norm_image_channel_batch_samples=self.norm_image_channel_batch_samples,
                contact_detection_threshold_k=self.contact_detection_threshold_k,
                reuse_norm_repo_id=self.reuse_norm_repo_id,
                load_fingertip_wrench=self.load_fingertip_wrench,
                dynamic_tactile_coordinate_dir=self.dynamic_tactile_coordinate_dir,
                task_balanced_sampling=self.task_balanced_sampling,
                non_tactile_dropout_ratio=self.non_tactile_dropout_ratio,
                use_val_dataset=self.use_val_dataset,
                val_ratio=self.val_ratio,
                create_train_val_split=self.create_train_val_split,
                bind_train_val_split_to_dataset_config=self.bind_train_val_split_to_dataset_config,
                seed=self.seed,
                holdout_first_n_episodes=self.holdout_first_n_episodes,
                grasp_event_table_name=self.grasp_event_table_name,
                critical_window_oversample_factor=self.critical_window_oversample_factor,
            ),
        )

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "data", self._build_data_factory())
        if self.lr_decay_till_end:
            if not isinstance(self.lr_schedule, _optimizer.CosineDecaySchedule):
                raise ValueError("lr_decay_till_end requires CosineDecaySchedule")
            object.__setattr__(
                self, "lr_schedule", dataclasses.replace(self.lr_schedule, decay_steps=self.num_train_steps)
            )
        self._apply_model_options(include_assets_dir=False)

    def _apply_model_options(self, *, include_assets_dir: bool) -> None:
        model_updates = {}
        calculated_action_dim = 2 * self.single_arm_action_rep_dim + 9 + self.reserved_action_dim
        if self.model.action_dim != calculated_action_dim:
            model_updates["action_dim"] = calculated_action_dim
        if isinstance(self.model, FTP1ModelConfig) and self.model.disable_history != self.disable_history:
            model_updates["disable_history"] = self.disable_history
        if include_assets_dir and isinstance(self.model, FTP1ModelConfig) and self.model.assets_dir is None:
            model_updates["assets_dir"] = self.assets_base_dir
        if model_updates:
            object.__setattr__(self, "model", dataclasses.replace(self.model, **model_updates))
        self.model.set_single_hand_num_tactile_areas(self.single_hand_num_tactile_areas)

    def _validate_training_mode_fields(self) -> None:
        unsupported_fields = {
            "tactile_mae_mask_ratio": "This training option is not supported.",
            "train_vlm_branch": "Partial branch-freeze training is not supported.",
            "train_action_branch": "Partial branch-freeze training is not supported.",
            "train_tactile_branch": "Partial branch-freeze training is not supported.",
        }
        configured_fields = {name: getattr(self, name) for name in unsupported_fields if name in vars(self)}
        if not configured_fields:
            return
        details = ", ".join(f"{name}={value!r}" for name, value in sorted(configured_fields.items()))
        guidance = " ".join(unsupported_fields[name] for name in sorted(configured_fields))
        raise ValueError(f"Unsupported FTP1 training-mode fields: {details}. {guidance}")

    def finalize_config(self) -> None:
        self._validate_training_mode_fields()
        object.__setattr__(self, "data", self._build_data_factory())
        self._apply_model_options(include_assets_dir=True)
        if isinstance(self.model, FTP1ModelConfig):
            self.model.finalize_config(assets_dir=self.assets_base_dir)


NORM_PARAMS_SNAPSHOT_KEYS = (
    "repo_id",
    "dataset_config_path",
    "action_down_sample_steps",
    "action_start_offset",
    "state_down_sample_steps",
    "image_down_sample_steps",
    "tactile_down_sample_steps",
    "disable_history",
    "proprioception_pose_rep",
    "action_pose_rep",
    "proprioception_joint_rep",
    "action_joint_rep",
    "norm_type",
    "independent_norm_mode",
    "norm_time_dim",
    "norm_image_tactile_mode",
    "norm_image_channel_pool_max_size",
    "norm_image_channel_batch_samples",
    "holdout_first_n_episodes",
    "grasp_event_table_name",
    "critical_window_oversample_factor",
    "contact_detection_threshold_k",
)


def get_norm_params_snapshot(config: TrainConfig) -> dict | None:
    if not isinstance(config, FTP1TrainConfig):
        return None
    out = {}
    for key in NORM_PARAMS_SNAPSHOT_KEYS:
        if not hasattr(config, key):
            continue
        value = getattr(config, key)
        out[key] = str(value) if isinstance(value, pathlib.Path) else value
    return out


def check_norm_params_snapshot_matches(
    saved: dict, current: dict, *, ignored_keys: set[str] | None = None
) -> list[str]:
    ignored_keys = ignored_keys or set()
    diffs = []
    for key in sorted(set(saved) | set(current)):
        if key in ignored_keys:
            continue
        saved_value = saved.get(key)
        current_value = current.get(key)
        if saved_value != current_value:
            diffs.append(f"  {key}: saved={saved_value!r} vs current={current_value!r}")
    return diffs


_CONFIGS = [
    FTP1TrainConfig(
        name="ftp1",
        model=FTP1ModelConfig(action_horizon=FTP1_ACTION_HORIZON),
        num_train_steps=30_000,
    ),
]
_CONFIGS_DICT = {config.name: config for config in _CONFIGS}


def cli() -> TrainConfig:
    return tyro.extras.overridable_config_cli({name: (name, config) for name, config in _CONFIGS_DICT.items()})


def get_config(config_name: str) -> TrainConfig:
    """Return the named training configuration."""
    if config_name not in _CONFIGS_DICT:
        closest = difflib.get_close_matches(config_name, _CONFIGS_DICT.keys(), n=1, cutoff=0.0)
        closest_str = f" Did you mean '{closest[0]}'? " if closest else ""
        raise ValueError(f"Config '{config_name}' not found.{closest_str}")
    return _CONFIGS_DICT[config_name]
