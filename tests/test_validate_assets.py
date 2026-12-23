from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from caft.tasks import TASKS  # noqa: E402
from caft.tasks import build_tactile_input_config  # noqa: E402
from scripts.validate_assets import validate_checkpoint  # noqa: E402


def test_validate_prepared_checkpoint() -> None:
    spec = TASKS["insert_hole"]
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = Path(tmp)
        tokenizer_dir = checkpoint / "hpt_tokenizer"
        normalization_dir = checkpoint / "normalization"
        domain_dir = normalization_dir / spec.domain
        tokenizer_dir.mkdir()
        domain_dir.mkdir(parents=True)
        (checkpoint / "model.safetensors").write_bytes(b"model")
        (tokenizer_dir / "UniVTACContactForceV2_matrix_9_8_3.safetensors").write_bytes(b"tokenizer")
        (normalization_dir / "share_norm_stats_all_t0_zscore.json").write_text("{}")
        (domain_dir / "independent_norm_stats_all_t0_zscore.json").write_text("{}")
        np.save(normalization_dir / "coordinate_grid.npy", np.zeros((2, 9, 8, 3), dtype=np.float32))
        (checkpoint / "model_config.json").write_text(
            json.dumps(
                {
                    "tactile_tokenizer_config": {
                        "matrix_encoder_type": "fourier_cnn_shared4x4_temporal_transformer",
                        "matrix_encoder_history": 9,
                        "matrix_coordinate_grid_path": "normalization/coordinate_grid.npy",
                    }
                }
            )
        )
        (checkpoint / "tactile_input_config_file.json").write_text(json.dumps(build_tactile_input_config(spec)))
        (checkpoint / "task.json").write_text(
            json.dumps(
                {
                    "task": spec.name,
                    "domain": spec.domain,
                    "action_joint_rep": "mix",
                }
            )
        )

        assert validate_checkpoint(checkpoint, "insert_hole") == []
