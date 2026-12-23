"""Model input containers and shared model configuration."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import torch


@dataclasses.dataclass
class Observation:
    """Model input produced by data loading or inference preprocessing."""

    images: dict[str, Any]
    image_masks: dict[str, Any]
    state: Any
    state_masks: Any | None = None
    image_function_areas: dict[str, Any] | None = None
    tokenized_prompt: Any | None = None
    tokenized_prompt_mask: Any | None = None
    token_ar_mask: Any | None = None
    token_loss_mask: Any | None = None
    tactiles: dict | None = None
    tactile_encoder_inputs: dict[str, Any] | None = None
    tactile_encoder_spatial_masks: dict | None = None
    tactile_function_areas: dict[str, Any] | None = None
    tactile_sensors: dict[str, list[str]] | None = None
    fingertip_wrench: Any | None = None
    fingertip_wrench_mask: Any | None = None
    fingertip_wrench_function_areas: Any | None = None
    tactile_coordinate_grids: dict[str, Any] | None = None
    tactile_coordinate_mask: dict[str, Any] | None = None
    tactile_history_mask: Any | None = None
    tactile_history_offsets: Any | None = None
    tactile_history_time_offsets_s: Any | None = None
    tactile_spatial_mask: dict | None = None
    foretac_history_spatial_mask: dict | None = None
    foretac_future_spatial_mask: dict | None = None
    foretac_history: dict | None = None
    foretac_future: dict | None = None
    foretac_history_mask: Any | None = None
    foretac_future_mask: Any | None = None
    domain_names: list[str] | None = None
    data_idx: Any | None = None
    action_masks: Any | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Observation:
        """Build an Observation from a batched sample dictionary."""
        if ("tokenized_prompt" in data) != ("tokenized_prompt_mask" in data):
            raise ValueError("tokenized_prompt and tokenized_prompt_mask must be provided together.")
        for key, image in data["image"].items():
            if isinstance(image, np.ndarray) and image.dtype == np.uint8:
                data["image"][key] = image.astype(np.float32) / 255.0 * 2.0 - 1.0
            elif isinstance(image, torch.Tensor) and image.dtype == torch.uint8:
                data["image"][key] = image.to(torch.float32).permute(0, 3, 1, 2) / 255.0 * 2.0 - 1.0

        return cls(
            tactile_history_mask=data.get("tactile_history_mask"),
            tactile_history_offsets=data.get("tactile_history_offsets"),
            tactile_history_time_offsets_s=data.get("tactile_history_time_offsets_s"),
            tactile_spatial_mask=data.get("tactile_spatial_mask"),
            foretac_history_spatial_mask=data.get("foretac_history_spatial_mask"),
            foretac_future_spatial_mask=data.get("foretac_future_spatial_mask"),
            foretac_history=data.get("foretac_history"),
            foretac_future=data.get("foretac_future"),
            foretac_history_mask=data.get("foretac_history_mask"),
            foretac_future_mask=data.get("foretac_future_mask"),
            images=data["image"],
            image_masks=data["image_mask"],
            state=data["state"],
            state_masks=data.get("state_mask"),
            tokenized_prompt=data.get("tokenized_prompt"),
            tokenized_prompt_mask=data.get("tokenized_prompt_mask"),
            token_ar_mask=data.get("token_ar_mask"),
            token_loss_mask=data.get("token_loss_mask"),
            tactiles=data.get("tactile"),
            tactile_encoder_inputs=data.get("tactile_encoder_inputs"),
            tactile_encoder_spatial_masks=data.get("tactile_encoder_spatial_masks"),
            tactile_function_areas=data.get("tactile_function_area"),
            tactile_sensors=data.get("tactile_sensor"),
            fingertip_wrench=data.get("fingertip_wrench"),
            fingertip_wrench_mask=data.get("fingertip_wrench_mask"),
            fingertip_wrench_function_areas=data.get("fingertip_wrench_function_area"),
            tactile_coordinate_grids=data.get("tactile_coordinate_grids"),
            tactile_coordinate_mask=data.get("tactile_coordinate_mask"),
            image_function_areas=data.get("image_function_area"),
            domain_names=data.get("domain_name"),
            action_masks=data.get("action_mask"),
            data_idx=data.get("data_idx"),
        )


@dataclasses.dataclass(frozen=True)
class BaseModelConfig:
    action_dim: int
    action_horizon: int
    max_token_len: int
