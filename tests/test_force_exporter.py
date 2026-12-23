from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.univtac.fem_force_exporter import _scatter_force_grid  # noqa: E402


def test_scatter_force_grid_preserves_vector_sum() -> None:
    xy = np.array([[0.0, 0.0], [0.01, 0.01]], dtype=np.float64)
    force = np.array([[1.0, 2.0, 3.0], [-0.5, 0.25, 4.0]], dtype=np.float64)
    bounds = np.array([[0.0, 0.0], [0.01, 0.01]], dtype=np.float64)

    grid = _scatter_force_grid(xy, force, bounds, (9, 8))

    assert grid.shape == (9, 8, 3)
    np.testing.assert_allclose(grid.sum(axis=(0, 1)), force.sum(axis=0))
