"""CAFT encoder checkpoint loading and initialization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from caft.file_utils import save_npy_atomic


def load_checkpoint_state(path: str | Path) -> dict[str, torch.Tensor]:
    """Load a CAFT encoder or policy state dictionary."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise TypeError(f"Expected a state dictionary in {path}, got {type(state).__name__}")
    return state


def extract_coordinate_grid(checkpoint_path: str | Path, output_path: str | Path) -> Path:
    """Extract the fixed local XYZ grid stored in a CAFT encoder checkpoint."""
    state = load_checkpoint_state(checkpoint_path)
    grid = state.get("coordinate_grid")
    if grid is None:
        raise KeyError(f"Checkpoint {checkpoint_path} does not contain the coordinate_grid buffer")
    if isinstance(grid, torch.Tensor):
        grid = grid.detach().cpu().numpy()
    grid = np.asarray(grid, dtype=np.float32)
    if grid.shape not in {(9, 8, 3), (2, 9, 8, 3)} or not np.isfinite(grid).all():
        raise ValueError(f"Invalid coordinate_grid shape or values: {grid.shape}")
    return save_npy_atomic(output_path, grid)


def find_target_tokenizers(model: torch.nn.Module) -> list[torch.nn.Module]:
    """Return the matrix tokenizers used by the CAFT/FTP-1 integration."""
    encoder = getattr(model, "hpt_tactile_encoder", None)
    if encoder is None:
        raise ValueError("Model does not contain an FTP-1 tactile encoder")
    found = []
    for tokenizer in encoder.tokenizers.values():
        config = getattr(tokenizer, "tokenizer_config", None)
        encoder_type = getattr(config, "matrix_encoder_type", "")
        if (
            getattr(tokenizer, "encoder_type", None) == "matrix"
            and getattr(tokenizer, "data_shape", None) == (9, 8, 3)
            and str(encoder_type).startswith("fourier_cnn_shared4x4")
        ):
            found.append(tokenizer)
    if not found:
        raise ValueError("No shared 9x8x3 CAFT tactile tokenizer found in the model")
    return found


def initialize_caft_encoder(model: torch.nn.Module, checkpoint_path: str | Path) -> dict[str, Any]:
    """Copy pretrained spatial and temporal CAFT weights into a policy model."""
    state = load_checkpoint_state(checkpoint_path)
    reports = []

    for tokenizer in find_target_tokenizers(model):
        expected_spatial = set(tokenizer.cnn_encoder.state_dict())
        spatial = {
            key: value
            for key, value in state.items()
            if key in expected_spatial and key.startswith(("cnn.", "proj.", "coordinate_grid", "coordinate_center"))
        }
        missing_spatial = sorted(expected_spatial - set(spatial))
        if missing_spatial:
            raise KeyError(f"CAFT checkpoint is missing spatial tensors: {missing_spatial}")
        tokenizer.cnn_encoder.load_state_dict(spatial, strict=True)

        temporal: dict[str, torch.Tensor] = {}
        if hasattr(tokenizer, "temporal"):
            expected_temporal = set(tokenizer.temporal.state_dict())
            temporal = {
                key.removeprefix("temporal."): value
                for key, value in state.items()
                if key.startswith("temporal.") and key.removeprefix("temporal.") in expected_temporal
            }
            missing_temporal = sorted(expected_temporal - set(temporal))
            if missing_temporal:
                raise KeyError(f"CAFT checkpoint is missing temporal tensors: {missing_temporal}")
            tokenizer.temporal.load_state_dict(temporal, strict=True)

        reports.append(
            {
                "tokenizer": getattr(tokenizer, "tokenizer_name", type(tokenizer).__name__),
                "spatial_tensors": len(spatial),
                "temporal_tensors": len(temporal),
            }
        )

    return {
        "checkpoint": str(Path(checkpoint_path).resolve()),
        "tokenizers": reports,
    }
