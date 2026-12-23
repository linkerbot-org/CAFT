"""Optional pad-level surface wrench loading and normalization.

The arrays are exported by UniVTAC as ``[T, 6]`` in the pad-local frame,
ordered ``[Fx, Fy, Fz, Tx, Ty, Tz]``.  This module deliberately keeps them
outside the generic tactile normalization contract: FEM grids and wrench
values have different feature geometry and must not share statistics.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def pad_wrench_sample(arrays, frame_indices, *, stats_path=None, normalize=True):
    left, right = arrays
    idx = np.asarray(frame_indices, dtype=np.int64)
    raw = np.stack([np.asarray(left[idx]), np.asarray(right[idx])], axis=1).astype(np.float32)
    if raw.ndim != 3 or raw.shape[-1] != 6:
        raise ValueError(f"Expected two [T,6] pad wrench arrays, got {raw.shape}")
    if not np.isfinite(raw).all():
        raise ValueError("Pad wrench contains non-finite values")
    mask = np.ones(raw.shape[:2], dtype=bool)
    values = raw
    if normalize:
        if stats_path is None or not Path(stats_path).is_file():
            raise FileNotFoundError(f"Pad wrench norm stats are unavailable: {stats_path}")
        stats = json.loads(Path(stats_path).read_text())
        values = (raw - np.asarray(stats["mean"], dtype=np.float32)) / np.asarray(stats["std"], dtype=np.float32)
        values = np.clip(values, -10.0, 10.0).astype(np.float32)
    # The first two fixed component IDs are the left and right pad slots.
    areas = np.asarray([0, 1], dtype=np.int64)
    return {
        "fingertip_wrench": values,
        "fingertip_wrench_mask": mask,
        "fingertip_wrench_function_area": areas,
    }


def write_pad_wrench_norm_stats(arrays, frame_indices, path):
    idx = np.asarray(frame_indices, dtype=np.int64)
    left, right = arrays
    values = np.concatenate([np.asarray(left[idx]), np.asarray(right[idx])], axis=0).astype(np.float64)
    if values.ndim != 2 or values.shape[-1] != 6 or not np.isfinite(values).all():
        raise ValueError("Invalid pad wrench values while computing normalization statistics")
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std[~np.isfinite(std) | (std < 1e-8)] = 1.0
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"mean": mean.tolist(), "std": std.tolist()}, indent=2) + "\n")
