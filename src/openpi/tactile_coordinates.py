"""Read optional metric coordinate arrays using the tactile history's indices."""

from pathlib import Path

import numpy as np


def validate_local_xyz_grid(grid, *, source="coordinate grid"):
    """Reject pre-reset/home-frame grids for the two-pad Sim6 9x8 layout.

    The canonical grid is in ``initial_gelpad_local`` metres: each pad is
    centered in x/y and has a surface z near 3-4 mm. The known bad export from
    before ``task.reset()`` had pad means near z=+27/-19 mm and a ~28 mm
    left/right RMS difference.
    """

    grid = np.asarray(grid, dtype=np.float32)
    if grid.shape != (2, 9, 8, 3) or not np.isfinite(grid).all():
        raise ValueError(f"{source}: expected finite [2,9,8,3] local XYZ grid, got {grid.shape}")
    pad_mean = grid.mean(axis=(1, 2))
    left_right_rms = float(np.sqrt(np.mean((grid[0] - grid[1]) ** 2)))
    if (
        np.abs(pad_mean[:, :2]).max() > 1e-3
        or not (pad_mean[:, 2] >= 0.002).all()
        or not (pad_mean[:, 2] <= 0.007).all()
        or left_right_rms > 1e-3
    ):
        raise ValueError(
            f"{source}: grid is not in reset-after initial_gelpad_local geometry "
            f"(pad_mean={pad_mean.tolist()}, left_right_rms={left_right_rms:.6g} m); "
            "expected xy centered near 0, z in [2,7] mm, and left/right RMS < 1 mm. "
            "Rebuild it with scripts/build_sim6_pretrain_coordinate_grid.py or the repaired exporter."
        )
    return grid


def load_local_xyz_grid(path, *, source=None):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(source or path)
    return validate_local_xyz_grid(np.load(path), source=source or str(path))


def read_coordinate_history(data, tactile_inputs, indices):
    result = {}
    for key, tactile in tactile_inputs.items():
        side, area = key.split("_tactile_", 1)
        source_key = f"{side}_tactile_coordinate_{area}"
        if source_key not in data:
            continue
        if tactile.ndim not in (4, 5):
            raise ValueError(f"Coordinate input requires matrix tactile: {key}: {tactile.shape}")
        expected = (*tactile.shape[:4], 3)
        # Index exactly the same clipped, chronological frames as tactile.
        coordinates = np.asarray(data[source_key][indices], dtype=np.float32)
        if coordinates.shape != expected or not np.isfinite(coordinates).all():
            raise ValueError(f"Invalid {source_key}: expected {expected}, got {coordinates.shape}")
        result[key] = coordinates
    return result
