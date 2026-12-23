"""Input validation helpers for standalone CAFT inference."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _shape_of(value: Any) -> tuple[int, ...]:
    shape = getattr(value, "shape", None)
    if shape is None:
        return ()
    return tuple(int(dim) for dim in shape)


def validate_tactile_inputs(
    tactiles: Mapping[str, Any] | None,
    expected_shapes: Mapping[str, tuple[int, ...]],
) -> None:
    """Validate tactile keys and shapes against a checkpoint's input contract."""
    if not expected_shapes:
        return
    if tactiles is None:
        expected = ", ".join(sorted(expected_shapes))
        raise ValueError(f"Missing tactile inputs. Expected key(s): {expected}")

    actual_keys = set(tactiles)
    expected_keys = set(expected_shapes)
    missing = sorted(expected_keys - actual_keys)
    unexpected = sorted(actual_keys - expected_keys)
    if missing:
        raise KeyError(f"Missing tactile input key(s): {missing}")
    if unexpected:
        raise KeyError(f"Unexpected tactile input key(s): {unexpected}")

    for key, expected_shape in expected_shapes.items():
        actual_shape = _shape_of(tactiles[key])
        if actual_shape != tuple(expected_shape):
            raise ValueError(
                f"Tactile input {key!r} must have shape {tuple(expected_shape)} "
                f"(oldest-to-newest history without a batch dimension); got {actual_shape}"
            )


def validate_state_input(state: Any, expected_dim: int) -> None:
    """Validate a single-frame state array before it is passed to the wrapper."""
    actual_shape = _shape_of(state)
    expected_shape = (1, int(expected_dim))
    if actual_shape != expected_shape:
        raise ValueError(f"State must have shape {expected_shape}; got {actual_shape}")
