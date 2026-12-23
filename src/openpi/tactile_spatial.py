"""Optional spatial validity for numerical tactile arrays.

Streams without spatial validity masks are returned unchanged.
"""

import numpy as np
import torch


def mask_values(values, mask):
    if mask is None:
        return values
    if tuple(mask.shape) != tuple(values.shape[:-1]):
        raise ValueError(f"Spatial mask {mask.shape} does not match tactile {values.shape}")
    if isinstance(values, torch.Tensor):
        return torch.where(mask.bool().unsqueeze(-1), values, torch.zeros_like(values))
    return np.where(np.asarray(mask, dtype=bool)[..., None], values, 0)


def mask_sample(sample):
    for name, field in (
        ("tactile", "tactile_spatial_mask"),
        ("foretac_history", "foretac_history_spatial_mask"),
        ("foretac_future", "foretac_future_spatial_mask"),
    ):
        for key, mask in sample.get(field, {}).items():
            sample[name][key] = mask_values(sample[name][key], mask)
    return sample


def masked_zscore_params(data, norm_time_dim):
    """NaNs are mask sentinels in the statistics cache only, never network inputs."""
    if norm_time_dim:
        raise ValueError("Marker force statistics must be time independent")
    data = np.asarray(data, dtype=np.float64)
    flat = data.reshape(-1, *data.shape[2:])
    valid = np.isfinite(flat)
    count = valid.sum(axis=0)
    safe = np.where(valid, flat, 0)
    mean = safe.sum(axis=0) / np.maximum(count, 1)
    variance = np.where(valid, (safe - mean) ** 2, 0).sum(axis=0) / np.maximum(count, 1)
    std = np.sqrt(variance)
    std[np.isclose(std, 0, atol=1e-8)] = 1
    return {"mean": mean, "std": std, "valid_count": count, "clip_normalized": False}
