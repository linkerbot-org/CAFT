"""PyTorch image helpers."""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812


def resize_with_pad_torch(
    images: torch.Tensor,
    height: int,
    width: int,
    mode: str = "bilinear",
) -> torch.Tensor:
    """Resize images to fit within the target size and pad to the exact size."""
    if images.shape[-1] <= 4:
        channels_last = True
        was_unbatched = images.dim() == 3
        if was_unbatched:
            images = images.unsqueeze(0)
        images = images.permute(0, 3, 1, 2)
    else:
        channels_last = False
        was_unbatched = images.dim() == 3
        if was_unbatched:
            images = images.unsqueeze(0)

    _, _, cur_height, cur_width = images.shape
    ratio = max(cur_width / width, cur_height / height)
    resized_height = int(cur_height / ratio)
    resized_width = int(cur_width / ratio)
    resized = F.interpolate(
        images,
        size=(resized_height, resized_width),
        mode=mode,
        align_corners=False if mode == "bilinear" else None,
    )

    if images.dtype == torch.uint8:
        resized = torch.round(resized).clamp(0, 255).to(torch.uint8)
    elif images.dtype == torch.float32:
        resized = resized.clamp(-1.0, 1.0)
    else:
        raise ValueError(f"Unsupported image dtype: {images.dtype}")

    pad_h0, remainder_h = divmod(height - resized_height, 2)
    pad_w0, remainder_w = divmod(width - resized_width, 2)
    padded = F.pad(
        resized,
        (pad_w0, pad_w0 + remainder_w, pad_h0, pad_h0 + remainder_h),
        mode="constant",
        value=0 if images.dtype == torch.uint8 else -1.0,
    )

    if channels_last:
        padded = padded.permute(0, 2, 3, 1)
        if was_unbatched:
            padded = padded.squeeze(0)
    elif was_unbatched:
        padded = padded.squeeze(0)
    return padded
