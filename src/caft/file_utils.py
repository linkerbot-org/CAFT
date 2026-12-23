"""File helpers shared by CAFT utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np

_GENERATED_NORMALIZATION_NAMES = {
    "contact_detection_thresholds.json",
    "dataset_stats.json",
    "norm_params_snapshot.json",
    "pad_wrench_norm.json",
    "tactile_input_config.json",
}
_GENERATED_NORMALIZATION_PREFIXES = (
    "action_group_frequency_stats_",
    "independent_norm_stats_",
    "share_norm_stats_",
)


def save_npy_atomic(path: str | Path, array: np.ndarray) -> Path:
    """Atomically write a NumPy array without changing the requested suffix."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.tmp")
    with temporary_path.open("wb") as handle:
        np.save(handle, array)
    temporary_path.replace(output_path)
    return output_path


def clear_generated_normalization_assets(
    root: str | Path,
    *,
    remove_train_val_splits: bool = False,
) -> None:
    """Remove generated normalization files while preserving unrelated assets."""
    root_path = Path(root)
    if not root_path.exists():
        return
    for path in root_path.rglob("*"):
        if not path.is_file():
            continue
        name = path.name
        generated = name in _GENERATED_NORMALIZATION_NAMES or name.startswith(_GENERATED_NORMALIZATION_PREFIXES)
        split_file = remove_train_val_splits and name.startswith("train_val_split")
        if generated or split_file:
            path.unlink()
