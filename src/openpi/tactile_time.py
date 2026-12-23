"""Causal tactile history sampling in physical seconds, independent of sensor rate."""

import numpy as np


def validate_time_offsets(offsets):
    values = np.asarray(offsets, dtype=np.float64)
    if (
        values.ndim != 1
        or not len(values)
        or not np.isfinite(values).all()
        or values[-1] != 0
        or np.any(np.diff(values) <= 0)
    ):
        raise ValueError("History seconds must be finite, strictly increasing and end at zero")
    return values


def relative_timestamps(values, scale=1.0):
    """Subtract the origin before casting so integer nanoseconds retain precision."""
    values = np.asarray(values)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Timestamps must be a nonempty finite vector")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Timestamp scale must be finite and positive")
    result = (values - values[0]).astype(np.float64) * scale
    if np.any(np.diff(result) <= 0):
        raise ValueError("Timestamps within an episode must be strictly increasing")
    return result


def sample_history_seconds(timestamps_s, anchor, offsets_s, *, start=0, end=None):
    """Select the latest observation at/before each query, never a future frame.

    Returns indices, validity and *actual* selected time offsets. Episode-start
    replicas are invalid. Duplicate selections from a low-rate stream are also
    invalid except for their latest query, avoiding invented temporal evidence.
    """
    times = np.asarray(timestamps_s, dtype=np.float64)
    offsets = validate_time_offsets(offsets_s)
    end = len(times) if end is None else end
    if not 0 <= start <= anchor < end <= len(times):
        raise ValueError("Anchor must lie inside the episode")
    episode = times[start:end]
    if not np.isfinite(episode).all() or np.any(np.diff(episode) <= 0):
        raise ValueError("Episode timestamps must be finite and strictly increasing")
    queries = times[anchor] + offsets
    # A sub-nanosecond tolerance handles arithmetic at exact sample boundaries.
    indices = np.searchsorted(episode, queries + 1e-9, side="right") - 1 + start
    valid = indices >= start
    indices = np.clip(indices, start, anchor)
    valid[:-1] &= indices[:-1] != indices[1:]
    return indices, valid, (times[indices] - times[anchor]).astype(np.float32)


def read_zarr_timestamps(root):
    """Read declared seconds or the repository's standard seconds-valued timestamps.

    Non-second `data/timestamps` must declare `timestamp_scale_to_seconds` on
    the array (e.g. 1e-9 for nanoseconds). Never infer units from magnitude.
    """
    for key in ("auxiliary/time_s", "data/timestamps_s", "data/timestamps"):
        if key in root:
            array = root[key]
            values = np.asarray(array)
            scale = float(array.attrs.get("timestamp_scale_to_seconds", 1.0))
            if values.ndim != 1 or not np.isfinite(values).all() or scale <= 0 or not np.isfinite(scale):
                raise ValueError(f"Invalid timestamp array: {key}")
            # Concatenated episodes can reset their clocks; validate order per sample/episode.
            return (values - values[0]).astype(np.float64) * scale
    return None
