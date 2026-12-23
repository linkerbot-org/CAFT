"""Opt-in force-axis availability for normalized scalar and vector tactile grids.

Raw dataset tensors retain their native scalar/three-axis shape. Masks are
metadata created after normalization, never normalized or Fourier-expanded.
Scalar readings occupy the local-normal slot without implying Newton calibration.
"""

import math

import torch
from torch import nn

from openpi.models_pytorch.ftp1_blocks import MatrixCNNCoordinateConcatEncoder
from openpi.models_pytorch.ftp1_blocks import MatrixCNNEncoder


class MaskedMatrixCNNEncoder(MatrixCNNEncoder):
    """Framewise Fourier CNN with explicit force-axis masks at its input."""

    uses_coordinate_grid = False

    def __init__(
        self,
        input_shape,
        output_dim,
        num_layers=3,
        fourier_dim=8,
        min_period=1e-3,
        max_period=1.0,
        force_channel_mask=None,
        coordinate_grid=None,
        coordinate_encoding="fourier",
        coordinate_length_scale_m=0.01,
        coordinate_max_frequency=4.0,
    ):
        shape = tuple(input_shape)
        if len(shape) not in (2, 3) or (len(shape) == 3 and shape[-1] not in (1, 3)):
            raise ValueError("Masked matrix input must be [H,W], [H,W,1], or [H,W,3]")
        self.height, self.width = shape[:2]
        self.source_channels = shape[-1] if len(shape) == 3 else 1
        if min(self.height, self.width) < 1 or num_layers < 1:
            raise ValueError("Grid dimensions and num_layers must be positive")
        if fourier_dim < 2 or fourier_dim % 2 or not 0 < min_period <= max_period:
            raise ValueError("Require positive even fourier_dim and 0 < min_period <= max_period")
        default_mask = (False, False, True) if self.source_channels == 1 else (True, True, True)
        validity = torch.as_tensor(default_mask if force_channel_mask is None else force_channel_mask)
        if validity.shape != (3,) or not ((validity == 0) | (validity == 1)).all():
            raise ValueError("force_channel_mask must contain three binary values")
        if self.source_channels == 1 and validity[:2].any():
            raise ValueError("Scalar tactile cannot expose unavailable X/Y force channels")
        # Preserve the force-feature order and initialization. Zero-initialized
        # mask kernels keep the all-valid behavior unchanged.
        super().__init__((self.height, self.width, 3), output_dim, num_layers, fourier_dim, min_period, max_period)
        self.source_shape = shape
        self.register_buffer("force_channel_mask", validity.bool())
        self.force_feature_channels = 3 * (1 + fourier_dim)
        self.coordinate_feature_channels = 0
        if self.uses_coordinate_grid:
            if coordinate_encoding not in ("raw", "fourier"):
                raise ValueError("coordinate_encoding must be raw or fourier")
            if not math.isfinite(coordinate_length_scale_m) or coordinate_length_scale_m <= 0:
                raise ValueError("coordinate_length_scale_m must be positive and finite")
            if not math.isfinite(coordinate_max_frequency) or coordinate_max_frequency < 1:
                raise ValueError("coordinate_max_frequency must be finite and at least one")
            if coordinate_grid is None:
                raise ValueError("Coordinate-masked encoder requires a geometry-derived coordinate grid")
            grid = torch.as_tensor(coordinate_grid, dtype=torch.float32)
            if grid.ndim == 3:
                grid = grid.unsqueeze(0)
            if grid.ndim != 4 or tuple(grid.shape[1:]) != (self.height, self.width, 3) or grid.shape[0] < 1:
                raise ValueError("coordinate_grid must be [N,H,W,3] or [H,W,3] matching the force grid")
            if not torch.isfinite(grid).all():
                raise ValueError("coordinate_grid contains non-finite values")
            self.register_buffer("coordinate_grid", grid.clone())
            self.coordinate_encoding = coordinate_encoding
            self.coordinate_length_scale_m = coordinate_length_scale_m
            self.coordinate_max_frequency = coordinate_max_frequency
            self.coordinate_feature_channels = 3 * (1 + fourier_dim) if coordinate_encoding == "fourier" else 3
        original = self.cnn[0]
        rng_state = torch.get_rng_state()
        widened = nn.Conv2d(
            self.force_feature_channels + 3 + self.coordinate_feature_channels,
            original.out_channels,
            kernel_size=3,
            padding=1,
        )
        torch.set_rng_state(rng_state)
        with torch.no_grad():
            widened.weight.zero_()
            widened.weight[:, : self.force_feature_channels].copy_(original.weight)
            widened.bias.copy_(original.bias)
        self.cnn[0] = widened

    def force_features(self, values, force_channel_mask=None):
        """Return [raw XYZ, Fourier XYZ, mask XYZ] in channel-first format.

        values is [B,T,N,H,W,C]. Optional masks broadcast to its three-axis
        expanded shape. They can only remove axes allowed by the config.
        """
        if self.source_channels == 1:
            values = torch.cat((torch.zeros_like(values).expand(*values.shape[:-1], 2), values), dim=-1)
        mask = self.force_channel_mask.expand_as(values)
        if force_channel_mask is not None:
            provided = torch.as_tensor(force_channel_mask, device=values.device)
            if not ((provided == 0) | (provided == 1)).all():
                raise ValueError("Runtime force_channel_mask must be binary")
            mask = mask & torch.broadcast_to(provided.bool(), values.shape)
        # Mask before sin/cos too: missing NaN placeholders must not contaminate
        # outputs or gradients. Then gate cosine features explicitly as well.
        values = torch.where(mask, values, 0.0)
        if not torch.isfinite(values).all():
            raise ValueError("Available tactile channels contain non-finite values")
        values = values.reshape(-1, self.height, self.width, 3).permute(0, 3, 1, 2)
        mask = mask.reshape(-1, self.height, self.width, 3).permute(0, 3, 1, 2)
        fourier = self._fourier_encode(values, self.fourier_dim, self.min_period, self.max_period).float()
        fourier = fourier * mask.repeat_interleave(self.fourier_dim, dim=1)
        return torch.cat((values, fourier, mask.float()), dim=1)

    def forward(self, x, coordinate_grid=None, force_channel_mask=None):
        if x.ndim != 3 + len(self.source_shape) or tuple(x.shape[3:]) != self.source_shape:
            raise ValueError(f"Expected [B,T,N,{self.source_shape}], got {tuple(x.shape)}")
        b, t, n = x.shape[:3]
        values = x.float()
        if len(self.source_shape) == 2:
            values = values.unsqueeze(-1)
        features = self.force_features(values, force_channel_mask)
        if self.uses_coordinate_grid:
            grid = self.coordinate_grid if coordinate_grid is None else coordinate_grid
            grid = torch.as_tensor(grid, device=x.device, dtype=torch.float32)
            expected = (self.height, self.width, 3)
            if grid.ndim == 4 and tuple(grid.shape[1:]) == expected and grid.shape[0] in (1, n):
                grid = grid.expand(n, -1, -1, -1)[None, None].expand(b, t, -1, -1, -1, -1)
            elif grid.ndim != 6 or tuple(grid.shape) != (b, t, n, *expected):
                raise ValueError("Coordinates must be [N,H,W,3] or dynamic [B,T,N,H,W,3]")
            if not torch.isfinite(grid).all():
                raise ValueError("coordinate_grid contains non-finite values")
            positions = self.position_features(grid.reshape(b * t * n, *expected))
            features = torch.cat((features, positions), dim=1)
        elif coordinate_grid is not None:
            raise ValueError("XYZ input requires a coordinate-aware masked encoder")
        return self.proj(self.cnn(features)).reshape(b, t, n, -1)


class MaskedMatrixCNNCoordinateConcatEncoder(MaskedMatrixCNNEncoder):
    """Masked force Fourier features + full XYZ PE, supporting dynamic EE XYZ."""

    uses_coordinate_grid = True
    position_features = MatrixCNNCoordinateConcatEncoder.position_features
