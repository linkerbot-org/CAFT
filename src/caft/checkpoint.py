"""Pure checkpoint metadata helpers."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import shutil
from typing import Any

PRIVATE_PATH_MARKERS = ("/home/", "/Users/", "/mnt/", "/data/", "/cephfs/", "/root/", "/tmp/")

_NORMALIZATION_EXACT_NAMES = {
    "contact_detection_thresholds.json",
    "pad_wrench_norm.json",
}
_NORMALIZATION_PREFIXES = (
    "independent_norm_stats_",
    "share_norm_stats_",
)


def sanitize_model_config(model_config: dict[str, Any]) -> dict[str, Any]:
    """Replace local dependency paths with checkpoint-relative settings."""
    clean = deepcopy(model_config)
    tokenizer = clean.setdefault("tactile_tokenizer_config", {})
    tokenizer["load_t3_pretrained_checkpoint"] = False
    tokenizer["cache_t3_pretrained_checkpoint_dir"] = None
    tokenizer["matrix_coordinate_grid_path"] = "normalization/coordinate_grid.npy"

    normalization_contract = tokenizer.get("shared4x4_input_normalization")
    if isinstance(normalization_contract, dict):
        normalization_contract.pop("coordinate_grid", None)
        normalization_contract.pop("coordinate_dir", None)

    clean["tactile_input_config_file"] = ""
    clean["assets_dir"] = None
    return clean


def copy_inference_normalization(source: str | Path, destination: str | Path) -> int:
    """Copy only normalization assets required by an exported inference checkpoint."""
    source_root = Path(source)
    if not source_root.is_dir():
        raise FileNotFoundError(f"Normalization directory not found: {source_root}")
    destination_root = Path(destination)
    destination_root.mkdir(parents=True, exist_ok=True)

    copied = 0
    for path in sorted(source_root.rglob("*")):
        if not path.is_file():
            continue
        if path.name not in _NORMALIZATION_EXACT_NAMES and not path.name.startswith(_NORMALIZATION_PREFIXES):
            continue
        target = destination_root / path.relative_to(source_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        copied += 1
    return copied
