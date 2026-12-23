from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from caft.tasks import TASKS  # noqa: E402
from caft.tasks import build_tactile_input_config  # noqa: E402


def test_task_registry_matches_dataset_configs() -> None:
    assert len(TASKS) == 6
    for name, spec in TASKS.items():
        dataset = json.loads((ROOT / "configs" / "datasets" / f"{name}.json").read_text())
        assert dataset["datasets"][0]["name"] == spec.domain


def test_caft_encoder_config_contains_shared_interface() -> None:
    config = json.loads((ROOT / "configs" / "caft_encoder.json").read_text())
    architecture = config["architecture"]
    assert architecture["matrix_encoder_type"] == "fourier_cnn_shared4x4_temporal_transformer"
    assert architecture["matrix_encoder_history"] == 9
    assert architecture["matrix_coordinate_concat"] is True
    assert architecture["state_input_mode"] == "adarms"
    assert len(config["normalization"]["pretrain_mean"]) == 2


def test_tactile_input_config_matches_training_contract() -> None:
    config = build_tactile_input_config(TASKS["insert_hole"])
    tactile = config["UniVTACInsertHoleForceV2"]["right_tactile_gripper"]
    assert tactile == {
        "shape": [9, 2, 9, 8, 3],
        "function_areas": [0, 1],
        "sensor": "UniVTACContactForceV2",
        "type": "matrix",
    }


def test_assets_manifest_has_public_placeholders() -> None:
    assets = json.loads((ROOT / "configs" / "assets.json").read_text())
    for key in ("pretrained_encoder", "post_trained_checkpoints", "datasets"):
        assert assets[key]["status"] == "Coming soon"
        assert assets[key]["url"].startswith("https://huggingface.co/")
    assert assets["base_policy"]["status"] == "Available"
