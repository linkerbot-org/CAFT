from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from caft.checkpoint import copy_inference_normalization  # noqa: E402
from caft.checkpoint import sanitize_model_config  # noqa: E402


def test_sanitize_model_config_removes_local_paths() -> None:
    source = {
        "assets_dir": "/home/user/assets",
        "tactile_input_config_file": "/home/user/qpos_tactile.json",
        "tactile_tokenizer_config": {
            "load_t3_pretrained_checkpoint": True,
            "cache_t3_pretrained_checkpoint_dir": "/home/user/t3-cache",
            "matrix_coordinate_grid_path": "/home/user/coordinate_grid.npy",
            "shared4x4_input_normalization": {
                "pretrain_mean": [[0.0, 0.0, 0.0]],
                "pretrain_scale": [[1.0, 1.0, 1.0]],
                "coordinate_grid": "/home/user/coordinate_grid.npy",
                "coordinate_dir": "/home/user/coordinates",
            },
        },
    }

    clean = sanitize_model_config(source)
    encoded = json.dumps(clean)
    tokenizer = clean["tactile_tokenizer_config"]

    assert "/home/" not in encoded
    assert clean["assets_dir"] is None
    assert clean["tactile_input_config_file"] == ""
    assert tokenizer["load_t3_pretrained_checkpoint"] is False
    assert tokenizer["cache_t3_pretrained_checkpoint_dir"] is None
    assert tokenizer["matrix_coordinate_grid_path"] == "normalization/coordinate_grid.npy"
    assert "coordinate_grid" not in tokenizer["shared4x4_input_normalization"]
    assert "coordinate_dir" not in tokenizer["shared4x4_input_normalization"]


def test_copy_inference_normalization_skips_local_reports() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / "source"
        destination = root / "destination"
        source.mkdir()
        (source / "share_norm_stats_all_t0_zscore.json").write_text("{}")
        (source / "dataset_stats.json").write_text('{"path": "/home/user/data"}')
        (source / "action_group_frequency_stats_train.json").write_text("{}")
        (source / "train_val_split.json").write_text("{}")
        (source / "norm_params_snapshot.json").write_text("{}")
        domain = source / "UniVTACInsertHoleForceV2"
        domain.mkdir()
        (domain / "independent_norm_stats_all_t0_zscore.json").write_text("{}")
        (domain / "train_val_split.json").write_text("{}")

        copied = copy_inference_normalization(source, destination)

        assert copied == 2
        assert (destination / "share_norm_stats_all_t0_zscore.json").is_file()
        assert (destination / domain.name / "independent_norm_stats_all_t0_zscore.json").is_file()
        assert not (destination / "dataset_stats.json").exists()
        assert not (destination / "action_group_frequency_stats_train.json").exists()
        assert not (destination / "train_val_split.json").exists()
        assert not (destination / domain.name / "train_val_split.json").exists()
