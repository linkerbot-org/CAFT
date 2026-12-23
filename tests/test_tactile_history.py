from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from caft.tactile_history import CAFT_HISTORY_OFFSETS  # noqa: E402
from caft.tactile_history import TactileHistory  # noqa: E402


def test_tactile_history_samples_canonical_offsets() -> None:
    history = TactileHistory()
    sampled = None
    for frame_index in range(40):
        sampled = history.append_and_sample(np.full((2, 9, 8, 3), frame_index, dtype=np.float32))

    assert sampled is not None
    assert sampled.shape == (9, 2, 9, 8, 3)
    expected = [39 + offset for offset in CAFT_HISTORY_OFFSETS]
    assert sampled[:, 0, 0, 0, 0].tolist() == expected


def test_tactile_history_clamps_at_episode_start() -> None:
    history = TactileHistory()
    history.append_and_sample(np.zeros((2, 9, 8, 3), dtype=np.float32))
    history.append_and_sample(np.ones((2, 9, 8, 3), dtype=np.float32))
    sampled = history.append_and_sample(np.full((2, 9, 8, 3), 2, dtype=np.float32))

    assert sampled.shape == (9, 2, 9, 8, 3)
    assert sampled[:-1, 0, 0, 0, 0].tolist() == [0] * 8
    assert float(sampled[-1, 0, 0, 0, 0]) == 2


def test_tactile_history_rejects_empty_offsets() -> None:
    try:
        TactileHistory(())
    except ValueError:
        return
    raise AssertionError("empty tactile history offsets should be rejected")
