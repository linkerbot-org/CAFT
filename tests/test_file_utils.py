from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from caft.file_utils import clear_generated_normalization_assets  # noqa: E402
from caft.file_utils import save_npy_atomic  # noqa: E402


def test_save_npy_atomic_preserves_exact_path() -> None:
    expected = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "nested" / "array.npy"
        realized = save_npy_atomic(output, expected)

        assert realized == output
        assert output.is_file()
        np.testing.assert_array_equal(np.load(output), expected)


def test_clear_generated_normalization_assets_preserves_split() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "share_norm_stats_all_t0_zscore.json").write_text("{}")
        (root / "dataset_stats.json").write_text("{}")
        (root / "train_val_split.json").write_text("{}")
        domain = root / "UniVTACInsertHoleForceV2"
        domain.mkdir()
        (domain / "independent_norm_stats_all_t0_zscore.json").write_text("{}")
        (domain / "contact_detection_thresholds.json").write_text("{}")

        clear_generated_normalization_assets(root)

        assert (root / "train_val_split.json").is_file()
        assert not (root / "share_norm_stats_all_t0_zscore.json").exists()
        assert not (root / "dataset_stats.json").exists()
        assert not (domain / "independent_norm_stats_all_t0_zscore.json").exists()
        assert not (domain / "contact_detection_thresholds.json").exists()

        clear_generated_normalization_assets(root, remove_train_val_splits=True)
        assert not (root / "train_val_split.json").exists()
