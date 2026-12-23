from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from caft.inference import validate_state_input  # noqa: E402
from caft.inference import validate_tactile_inputs  # noqa: E402


class _Array:
    def __init__(self, shape: tuple[int, ...]) -> None:
        self.shape = shape


def test_validate_tactile_inputs_accepts_caft_history() -> None:
    tactiles = {"right_tactile_gripper": _Array((9, 2, 9, 8, 3))}
    expected = {"right_tactile_gripper": (9, 2, 9, 8, 3)}
    validate_tactile_inputs(tactiles, expected)


def test_validate_tactile_inputs_rejects_single_frame() -> None:
    tactiles = {"right_tactile_gripper": _Array((2, 9, 8, 3))}
    expected = {"right_tactile_gripper": (9, 2, 9, 8, 3)}
    try:
        validate_tactile_inputs(tactiles, expected)
    except ValueError:
        return
    raise AssertionError("single-frame tactile input should be rejected")


def test_validate_state_input_accepts_single_sample() -> None:
    validate_state_input(_Array((1, 120)), 120)
