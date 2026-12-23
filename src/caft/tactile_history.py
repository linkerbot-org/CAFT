"""Tactile history sampling for online CAFT inference."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence

import numpy as np

CAFT_HISTORY_OFFSETS = (-31, -27, -23, -19, -15, -11, -7, -3, 0)


class TactileHistory:
    """Store policy-rate force frames and sample the canonical nine-frame history."""

    def __init__(self, offsets: Sequence[int] = CAFT_HISTORY_OFFSETS) -> None:
        self.offsets = tuple(int(offset) for offset in offsets)
        if not self.offsets:
            raise ValueError("Tactile history offsets must not be empty")
        if self.offsets[-1] != 0 or any(a >= b for a, b in zip(self.offsets, self.offsets[1:], strict=False)):
            raise ValueError("Tactile history offsets must be strictly increasing and end at zero")
        capacity = max(1, -min(self.offsets) + 1)
        self._frames: deque[np.ndarray] = deque(maxlen=capacity)

    def reset(self) -> None:
        self._frames.clear()

    def __len__(self) -> int:
        return len(self._frames)

    def append_and_sample(self, frame: np.ndarray) -> np.ndarray:
        """Append the current frame and return oldest-to-newest history."""
        current = np.asarray(frame, dtype=np.float32).copy()
        self._frames.append(current)
        frames = list(self._frames)
        current_index = len(frames) - 1
        indices = [max(0, current_index + offset) for offset in self.offsets]
        return np.stack([frames[index] for index in indices], axis=0)
