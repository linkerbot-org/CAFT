import dataclasses
import pathlib

from openpi.models import model as _model
import openpi.models.gemma as _gemma
from openpi.models_pytorch.tactile_history_autoencoder import TactileHistoryAEConfig

FTP1_SINGLE_HAND_NUM_TACTILE_AREAS = 24

FTP1_SINGLE_HAND_JOINT_DIM = 32

FTP1_SINGLE_ARM_JOINT_DIM = 7

# Single arm action representation dimension = 9 (wrist 9dof) + (arm joints) + (hand joints) = 9 + 7 + 32 = 48
FTP1_SINGLE_ARM_ACTION_REP_DIM = 9 + FTP1_SINGLE_ARM_JOINT_DIM + FTP1_SINGLE_HAND_JOINT_DIM

# Reserved dimension for the future usage.
FTP1_RESERVED_ACTION_DIM = 15

# Total action dimension: 2 * (9 wrist + 7 arm + 32 hand) + 9 head + 15 reserved.
# FTP1_ACTION_DIM = 2 * FTP1_SINGLE_ARM_ACTION_REP_DIM + 9 + FTP1_RESERVED_ACTION_DIM

FTP1_ACTION_HORIZON = 32

###################################################################################

# ${hand_side}_tactile_sensor_${name} --> T3-pretrained-checkpoints-url key (below).
T3_PRETRAINED_SENSOR_NAME_MAP = {
    "densetact": "densetact",
    "digit": "digit",
    "finray": "finray",
    "gs_black": "gs_black",
    "gs_tag": "gs_tag",
    "mini": "mini",
    "svelte": "svelte",
    "wedge": "wedge",
    "GelSightMini": "mini",
    "GelSightWedge": "wedge",
    "GelSightSvelte": "svelte",
    "GelSightFinray": "finray",
    "DIGIT": "digit",
    "DenseTact2": "densetact",
}

# the url to download the t3 pretrained checkpoint for the (hpt) tactile encoder.
# real url = base_url + T3_PRETRAINED_SENSOR_NAME_MAP[name] + ".pth"
T3_PRETRAINED_TACTILE_ENCODER_CHECKPOINTS_BASE_URL = (
    "https://huggingface.co/datasets/alanz-mit/FoundationTactile/resolve/main/models/t3_large/encoders/"
)

###################################################################################


@dataclasses.dataclass(frozen=True)
class FTP1TactileTokenizerConfig:
    """Configuration for FTP1HptTactileEncoder."""

    single_hand_num_tactile_areas: int = FTP1_SINGLE_HAND_NUM_TACTILE_AREAS

    # [state encoding]: FourierStateEncoder parameters for vector-type tactile data
    fourier_dim: int = 8  # Dimension of Fourier encoding for each state dimension
    fourier_min_period: float = 1e-3  # Minimum period for Fourier encoding
    fourier_max_period: float = 1.0  # Maximum period for Fourier encoding

    # [matrix_encoding]: MatrixCNNEncoder parameters for matrix-type tactile data
    cnn_num_layers: int = 3  # Number of CNN layers for matrix encoding
    matrix_encoder_type: str = "fourier_cnn"
    # Optional, checkpointed conversion from task-normalized FEM matrices to
    # the normalization used by the shared 4x4 force representation.
    shared4x4_input_normalization: dict | None = None
    # Opt-in masked Fourier encoders keep a shared Fx/Fy/normal interface.
    # None means scalar -> (False,False,True), vector -> (True,True,True).
    matrix_force_channel_mask: tuple[bool, bool, bool] | None = None
    matrix_encoder_width: int = 32
    matrix_encoder_latent_dim: int = 64
    matrix_encoder_history: int = 32
    matrix_temporal_width: int = 64
    # Optional fixed coordinate grid for FEM force-grid encoders.
    matrix_coordinate_grid_path: str | None = None
    matrix_coordinate_concat: bool = False
    matrix_coordinate_scale: float = 0.01
    # Uniform metric scaling only: coordinates stay in their recorded local frame.
    matrix_coordinate_length_scale_m: float = 0.01
    # Early coordinate fusion: raw xyz or xyz plus continuous Fourier PE.
    matrix_coordinate_encoding: str = "fourier"
    matrix_coordinate_max_frequency: float = 4.0
    # Optional fixed coordinate-frame origin subtracted before encoding.
    # Stored as [3] or [N,3] metres; None keeps the original frame.
    matrix_coordinate_center: list[float] | None = None
    # Explicitly append a binary coordinate-valid channel next to the coord features.
    matrix_coordinate_mask_channel: bool = False
    # Fixed sinusoidal token address (time, finger/pad id, local xyz summary)
    # added to shared4x4 frame tokens before the temporal mixer.
    matrix_token_address_encoding: bool = False
    matrix_token_address_scale: float = 0.1
    matrix_token_address_max_frequency: float = 32.0
    # Distinguish scalar pressure and vector force while reusing component IDs.
    matrix_modality_embeddings: bool = False
    # Keep fixed tactile-area identity embeddings by default.
    tactile_component_identity_embedding: bool = True
    # Optional, component-aligned fingertip wrench stream.
    fingertip_wrench_enabled: bool = False
    fingertip_wrench_slots: int = 0
    fingertip_wrench_input_dim: int = 6
    matrix_tactile_enabled: bool = True
    fingertip_wrench_encoder: str = "mlp"
    fingertip_wrench_temporal_width: int = 64
    # MatrixCNNEncoder sets cnn_hidden_dim to output_dim * 2.

    # [image_encoding]: Image-type tactile always uses the shared chunk encoder.
    frozen_shared_chunk: bool = False  # Whether to freeze shared chunk encoder parameters
    load_t3_pretrained_checkpoint: bool = True  # Whether to load t3 pretrained checkpoint for shared chunk encoder
    cache_t3_pretrained_checkpoint_dir: str | None = None

    def __post_init__(self):
        if self.matrix_force_channel_mask is not None:
            if self.matrix_encoder_type not in {
                "fourier_cnn_channel_masked",
                "fourier_cnn_coord_concat_channel_masked",
            }:
                raise ValueError("matrix_force_channel_mask requires a channel-masked matrix encoder")
            if len(self.matrix_force_channel_mask) != 3 or any(
                value not in (False, True) for value in self.matrix_force_channel_mask
            ):
                raise ValueError("matrix_force_channel_mask must contain three binary values")
        if self.shared4x4_input_normalization is not None and not self.matrix_encoder_type.startswith(
            "fourier_cnn_shared4x4"
        ):
            raise ValueError("shared4x4_input_normalization requires a shared-4x4 Fourier encoder")
        if self.matrix_coordinate_mask_channel and not self.matrix_coordinate_concat:
            raise ValueError("matrix_coordinate_mask_channel requires matrix_coordinate_concat")
        if not isinstance(self.matrix_token_address_scale, int | float) or self.matrix_token_address_scale < 0:
            raise ValueError("matrix_token_address_scale must be nonnegative")
        if (
            not isinstance(self.matrix_token_address_max_frequency, int | float)
            or self.matrix_token_address_max_frequency < 1
        ):
            raise ValueError("matrix_token_address_max_frequency must be at least 1")
        if self.fingertip_wrench_encoder not in {
            "mlp",
            "mlp_v2",
            "mlp_tcn",
            "fourier_cnn",
            "residual_tcn",
        }:
            raise ValueError("fingertip_wrench_encoder must be mlp, mlp_v2, mlp_tcn, fourier_cnn, or residual_tcn")
        if self.fingertip_wrench_temporal_width < 1:
            raise ValueError("fingertip_wrench_temporal_width must be positive")
        if self.fingertip_wrench_slots < 0:
            raise ValueError("fingertip_wrench_slots must be nonnegative")
        if self.fingertip_wrench_enabled and self.fingertip_wrench_slots < 1:
            raise ValueError("fingertip_wrench_enabled requires at least one fixed wrench slot")
        if self.fingertip_wrench_input_dim != 6:
            raise ValueError("fingertip_wrench_input_dim must be 6 ([Fx,Fy,Fz,Mx,My,Mz])")


@dataclasses.dataclass(frozen=True)
class FTP1ModelConfig(_model.BaseModelConfig):
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"
    action_expert_variant: _gemma.Variant = "gemma_300m"
    tactile_expert_variant: _gemma.Variant = "gemma_small"
    # Attention backend selection (forwarded to HF-style configs).
    # Values: "eager" (default), "sdpa", "flash_attention_2".
    attn_implementation: str = "eager"

    # Set the model specific defaults.
    action_dim: int = 32
    action_horizon: int = 32
    max_token_len: int = None  # type: ignore
    # This config option is not used directly by the model, but it is read by the ModelTransformFactory.
    discrete_state_input: bool = None  # type: ignore

    # State input mode: none, adarms, vl_expert, or action_expert.
    state_input_mode: str = "action_expert"  # 'none', 'adarms', 'vl_expert', 'action_expert'

    # Shared tactile encoder and optional tactile expert.
    use_tactile_input: bool = True
    # Keep the tactile encoder/expert parameters and token layout, but mask
    # out every action-expert ->
    # tactile-expert attention edge. The action branch then sees only the VLM
    # prefix and its own tokens, so tactile information cannot affect actions.
    disable_action_tactile_attention: bool = False
    disable_history: bool = True
    tactile_input_config_file: str | None = None
    tactile_tokenizer_config: FTP1TactileTokenizerConfig = dataclasses.field(default_factory=FTP1TactileTokenizerConfig)
    # Independent observed-history reconstruction branch; None disables it.
    tactile_history_ae: TactileHistoryAEConfig | None = None
    # Optional adapter fields retained for checkpoint metadata compatibility.
    # Non-None values are rejected during validation.
    universal_tactile_adapter: dict | None = None
    lingbot_touch_encoder: dict | None = None
    htt_taxel_adapter: dict | None = None
    # Matrix-sensor ForeTac path. Disabled by default.
    foretac_enabled: bool = False
    # Use current-frame tactile tokens for the action expert while keeping the
    # ForeTac predictor and auxiliary loss active.
    foretac_condition_action: bool = True
    # Use the ForeTac decoder hidden state directly as action tactile tokens.
    # This avoids re-encoding predicted force fields and exposes temporal context.
    foretac_condition_action_latent: bool = False
    # Optional auxiliary path: encode causal history, then retain current-time tokens.
    matrix_history_for_action: bool = False
    # Retain all observed time tokens for MoT instead of the final-time summary.
    matrix_action_all_history_tokens: bool = False
    foretac_history: int = 32
    foretac_horizon: int = 32
    foretac_taxels: int = 40  # Maximum flattened matrix size across configured sensors.
    foretac_loss_weight: float = 0.1
    foretac_teacher_fraction: float = 0.75
    # Assets directory for the model. Used to set default cache_t3_pretrained_checkpoint_dir if None.
    assets_dir: str | None = None

    def __post_init__(self):
        if self.disable_action_tactile_attention and not self.use_tactile_input:
            raise ValueError("disable_action_tactile_attention requires use_tactile_input=True")
        if isinstance(self.tactile_history_ae, dict):
            object.__setattr__(self, "tactile_history_ae", TactileHistoryAEConfig(**self.tactile_history_ae))
        unsupported_adapters = [
            name
            for name in ("universal_tactile_adapter", "lingbot_touch_encoder", "htt_taxel_adapter")
            if getattr(self, name) is not None
        ]
        if unsupported_adapters:
            raise ValueError(f"Unsupported tactile adapter configuration: {unsupported_adapters}")
        if self.tactile_history_ae is not None:
            ae = self.tactile_history_ae
            if (
                not self.use_tactile_input
                or self.disable_history
                or self.foretac_enabled
                or self.matrix_history_for_action
            ):
                raise ValueError("History AE requires ordinary tactile history, tactile input, and ForeTac disabled")
            if ae.matrix_enabled != self.tactile_tokenizer_config.matrix_tactile_enabled:
                raise ValueError("History AE matrix switch must match tokenizer")
            if ae.wrench_enabled != self.tactile_tokenizer_config.fingertip_wrench_enabled:
                raise ValueError("History AE wrench switch must match tokenizer")
        if self.tactile_tokenizer_config.fingertip_wrench_enabled and self.foretac_enabled:
            raise ValueError("Fingertip wrench is currently supported only with ordinary tactile history, not ForeTac")
        if self.matrix_action_all_history_tokens and (
            not self.matrix_history_for_action or self.foretac_condition_action_latent
        ):
            raise ValueError("All-history action tokens require matrix_history_for_action and no predicted latent")
        if self.matrix_history_for_action and (not self.foretac_enabled or self.foretac_condition_action):
            raise ValueError("matrix_history_for_action requires ForeTac-aux")
        if self.foretac_condition_action_latent and (not self.foretac_enabled or self.foretac_condition_action):
            raise ValueError("Latent conditioning requires ForeTac with foretac_condition_action=False")
        if self.foretac_enabled:
            if not self.use_tactile_input:
                raise ValueError("ForeTac requires tactile input")
            if min(self.foretac_history, self.foretac_horizon, self.foretac_taxels) < 1:
                raise ValueError("ForeTac history, horizon, and taxels must be positive")
            if not 0 <= self.foretac_teacher_fraction < 1 or self.foretac_loss_weight <= 0:
                raise ValueError("Invalid ForeTac curriculum or loss weight")
        attn_impl = str(getattr(self, "attn_implementation", "eager"))
        allowed_attn_impl = {"eager", "sdpa", "flash_attention_2"}
        if attn_impl not in allowed_attn_impl:
            raise ValueError(f"Invalid attn_implementation: {attn_impl}. Expected one of {sorted(allowed_attn_impl)}.")

        if self.max_token_len is None:
            object.__setattr__(self, "max_token_len", 150)
        if self.discrete_state_input is None:
            object.__setattr__(self, "discrete_state_input", False)
        if self.state_input_mode not in ["adarms", "vl_expert", "action_expert", "none"]:
            raise ValueError(
                f"Invalid state input mode: {self.state_input_mode}; "
                "expected one of ['adarms', 'vl_expert', 'action_expert', 'none']"
            )

    def set_single_hand_num_tactile_areas(self, single_hand_num_tactile_areas: int):
        object.__setattr__(
            self,
            "tactile_tokenizer_config",
            dataclasses.replace(
                self.tactile_tokenizer_config, single_hand_num_tactile_areas=single_hand_num_tactile_areas
            ),
        )

    def finalize_config(self, assets_dir: str | None = None):
        """Finalize the config after command line arguments are applied.

        Args:
            assets_dir: Assets directory to use. If None, uses self.assets_dir if set.
        """
        # Set cache_t3_pretrained_checkpoint_dir if None and assets_dir is provided
        if assets_dir is None:
            assets_dir = self.assets_dir

        if self.tactile_tokenizer_config.cache_t3_pretrained_checkpoint_dir is None and assets_dir is not None:
            cache_dir = pathlib.Path(assets_dir) / "checkpoints_t3_encoder_base"
            new_tokenizer_config = dataclasses.replace(
                self.tactile_tokenizer_config, cache_t3_pretrained_checkpoint_dir=str(cache_dir)
            )
            object.__setattr__(self, "tactile_tokenizer_config", new_tokenizer_config)
