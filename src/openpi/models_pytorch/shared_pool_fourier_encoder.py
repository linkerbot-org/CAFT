"""Fourier CNN with a shared 4x4 spatial readout for variable tactile grids."""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as functional

from openpi.models_pytorch.ftp1_blocks import CausalTemporalTokenEncoder
from openpi.models_pytorch.ftp1_blocks import MatrixCNNEncoder


class SharedPoolFourierCNNEncoder(nn.Module):
    """Fourier CNN with native feature maps pooled to a shared 4x4 grid.

    The 9x8x3 contract uses the same spatial CNN and projection layout as
    ``MatrixCNNEncoder``. Its output map is already 4x4; other grids use
    adaptive average pooling before the same shared projection.
    Scalar inputs are embedded on the Z channel, matching FTP1 convention.
    """

    def __init__(
        self,
        input_shape: tuple[int, ...],
        output_dim: int,
        num_layers: int = 3,
        fourier_dim: int = 8,
        min_period: float = 1e-3,
        max_period: float = 1.0,
        temporal_layers: int = 0,
        max_history: int = 9,
        coordinate_grid: torch.Tensor | None = None,
        coordinate_concat: bool = False,
        coordinate_encoding: str = "fourier",
        coordinate_length_scale_m: float = 0.01,
        coordinate_max_frequency: float = 4.0,
        coordinate_center: torch.Tensor | None = None,
        coordinate_mask_channel: bool = False,
        token_address_encoding: bool = False,
        token_address_scale: float = 0.1,
        token_address_max_frequency: float = 32.0,
        *,
        skip_final_proj: bool = False,
    ):
        super().__init__()
        if len(input_shape) not in (2, 3) or (len(input_shape) == 3 and input_shape[-1] not in (1, 3)):
            raise ValueError(f"Unsupported tactile matrix shape: {input_shape}")
        if skip_final_proj and (output_dim < 2 or output_dim % 2):
            raise ValueError("skip_final_proj requires an even output_dim of at least 2")
        # Construct the 9x8x3 parameterization so its 4x4 head and CNN weights
        # follow the standard checkpoint layout. When the final projection is
        # omitted, preserve the cnn.* and proj.1.* parameter paths.
        base_output_dim = output_dim // 2 if skip_final_proj else output_dim
        base = MatrixCNNEncoder((9, 8, 3), base_output_dim, num_layers, fourier_dim, min_period, max_period)
        self.cnn = base.cnn
        self.proj = nn.Sequential(base.proj[0], base.proj[1], base.proj[2]) if skip_final_proj else base.proj
        self.skip_final_proj = bool(skip_final_proj)
        self.input_shape = tuple(input_shape)
        self.output_dim = int(output_dim)
        self.fourier_dim = int(fourier_dim)
        self.min_period = float(min_period)
        self.max_period = float(max_period)
        self.temporal = (
            CausalTemporalTokenEncoder(output_dim, num_layers=2, max_len=max_history) if temporal_layers == 2 else None
        )
        if temporal_layers not in (0, 2):
            raise ValueError("temporal_layers must be 0 or 2")
        self.coordinate_concat = bool(coordinate_concat)
        self.coordinate_encoding = coordinate_encoding
        self.coordinate_length_scale_m = float(coordinate_length_scale_m)
        self.coordinate_max_frequency = float(coordinate_max_frequency)
        self.coordinate_feature_channels = 0
        self.coordinate_mask_channel = bool(coordinate_mask_channel)
        self.uses_coordinate_grid = bool(coordinate_concat)
        self.token_address_encoding = bool(token_address_encoding)
        self.token_address_scale = float(token_address_scale)
        self.token_address_max_frequency = float(token_address_max_frequency)
        if not math.isfinite(self.token_address_scale) or self.token_address_scale < 0.0:
            raise ValueError("token_address_scale must be finite and nonnegative")
        if not math.isfinite(self.token_address_max_frequency) or self.token_address_max_frequency < 1.0:
            raise ValueError("token_address_max_frequency must be finite and at least 1")
        if self.coordinate_mask_channel and not self.coordinate_concat:
            raise ValueError("coordinate_mask_channel requires coordinate_concat")
        if self.coordinate_concat:
            if coordinate_encoding not in ("raw", "fourier"):
                raise ValueError("coordinate_encoding must be raw or fourier")
            if coordinate_grid is None:
                raise ValueError("coordinate_concat requires a [N,9,8,3] coordinate grid")
            if not math.isfinite(self.coordinate_length_scale_m) or self.coordinate_length_scale_m <= 0:
                raise ValueError("coordinate_length_scale_m must be positive and finite")
            if not math.isfinite(self.coordinate_max_frequency) or self.coordinate_max_frequency < 1:
                raise ValueError("coordinate_max_frequency must be finite and at least 1")
            grid = torch.as_tensor(coordinate_grid, dtype=torch.float32)
            if grid.ndim == 3:
                grid = grid.unsqueeze(0)
            if grid.ndim != 4 or tuple(grid.shape[1:]) != (9, 8, 3) or grid.shape[0] < 1:
                raise ValueError(f"coordinate_grid must be [9,8,3] or [N,9,8,3], got {tuple(grid.shape)}")
            if not torch.isfinite(grid).all():
                raise ValueError("coordinate_grid contains non-finite values")
            self.register_buffer("coordinate_grid", grid.clone(), persistent=True)
            if coordinate_center is not None:
                center = torch.as_tensor(coordinate_center, dtype=torch.float32)
                if center.ndim == 1:
                    if center.shape != (3,) or not torch.isfinite(center).all():
                        raise ValueError("coordinate_center must be finite [3] or [N,3]")
                elif center.ndim == 2:
                    if center.shape[1] != 3 or center.shape[0] not in (1, grid.shape[0]):
                        raise ValueError(
                            f"coordinate_center must have shape [3] or [{grid.shape[0]},3] or [1,3], "
                            f"got {tuple(center.shape)}"
                        )
                    if not torch.isfinite(center).all():
                        raise ValueError("coordinate_center contains non-finite values")
                else:
                    raise ValueError("coordinate_center must have shape [3] or [N,3]")
                self.register_buffer("coordinate_center", center.clone(), persistent=True)
            else:
                self.register_buffer("coordinate_center", None, persistent=False)
            self.coordinate_base_channels = 3 * (1 + self.fourier_dim) if coordinate_encoding == "fourier" else 3
            self.coordinate_feature_channels = self.coordinate_base_channels + (
                1 if self.coordinate_mask_channel else 0
            )
            original = self.cnn[0]
            rng_state = torch.get_rng_state()
            fused = nn.Conv2d(
                original.in_channels + self.coordinate_feature_channels,
                original.out_channels,
                kernel_size=original.kernel_size,
                stride=original.stride,
                padding=original.padding,
                dilation=original.dilation,
                groups=original.groups,
                bias=original.bias is not None,
            )
            torch.set_rng_state(rng_state)
            with torch.no_grad():
                fused.weight.zero_()
                fused.weight[:, : original.in_channels].copy_(original.weight)
                if original.bias is not None:
                    fused.bias.copy_(original.bias)
            self.cnn[0] = fused
        else:
            self.register_buffer("coordinate_grid", None, persistent=False)
            self.register_buffer("coordinate_center", None, persistent=False)
            self.coordinate_base_channels = 0

    def _position_features(self, grid: torch.Tensor, pads: int | None = None) -> torch.Tensor:
        if self.coordinate_center is not None:
            center = self.coordinate_center.to(device=grid.device, dtype=grid.dtype)
            if center.ndim == 1:
                grid = grid - center.view(1, 1, 1, 3)
            else:
                if center.shape[0] == 1:
                    center = center.expand(grid.shape[0], 3)
                elif center.shape[0] != grid.shape[0]:
                    if pads is None or center.shape[0] != pads or grid.shape[0] % pads != 0:
                        raise ValueError(
                            f"coordinate_center has {center.shape[0]} pads but coordinate grid has {grid.shape[0]}"
                        )
                    center = center.unsqueeze(0).expand(grid.shape[0] // pads, -1, -1).reshape(grid.shape[0], 3)
                if center.shape[0] != grid.shape[0]:
                    raise ValueError(
                        f"coordinate_center has {center.shape[0]} pads but coordinate grid has {grid.shape[0]}"
                    )
                grid = grid - center.view(-1, 1, 1, 3)
        grid = (grid.float() / self.coordinate_length_scale_m).permute(0, 3, 1, 2)
        if self.coordinate_encoding == "raw":
            return grid
        fraction = torch.linspace(0, 1, self.fourier_dim // 2, device=grid.device, dtype=torch.float32)
        frequencies = self.coordinate_max_frequency**fraction
        angles = grid.unsqueeze(-1) * (math.pi * frequencies)
        pe = torch.cat((angles.sin(), angles.cos()), dim=-1).permute(0, 1, 4, 2, 3).flatten(1, 2)
        return torch.cat((grid, pe), dim=1)

    def _flatten_coordinates(
        self,
        coordinates: torch.Tensor,
        batch: int,
        n: int,
        height: int,
        width: int,
        device,
        batch_shape: tuple[int, int, int] | None,
    ) -> torch.Tensor:
        coords = torch.as_tensor(coordinates, device=device, dtype=torch.float32)
        if coords.ndim == 3:
            coords = coords.unsqueeze(0)
        if coords.ndim == 4:
            if tuple(coords.shape[1:]) != (height, width, 3):
                raise ValueError(f"Static coordinates must be [N,{height},{width},3], got {tuple(coords.shape)}")
            if coords.shape[0] == 1:
                return coords.expand(batch, -1, -1, -1)
            if coords.shape[0] == batch:
                return coords
            if coords.shape[0] == n:
                if batch % n != 0:
                    raise ValueError(f"Batch size {batch} is not divisible by coordinate pad count {n}")
                return coords.unsqueeze(0).expand(batch // n, -1, -1, -1, -1).reshape(batch, height, width, 3)
            if batch_shape is not None and batch_shape[2] == coords.shape[0]:
                if batch % batch_shape[2] != 0:
                    raise ValueError(f"Batch size {batch} is not divisible by coordinate pad count {batch_shape[2]}")
                return (
                    coords.unsqueeze(0).expand(batch // batch_shape[2], -1, -1, -1, -1).reshape(batch, height, width, 3)
                )
            raise ValueError(
                f"Static coordinates shape {tuple(coords.shape)} cannot match batch={batch}, pads={n}, "
                f"grid=({height},{width})"
            )
        if coords.ndim == 5:
            if batch_shape is None:
                raise ValueError("Dynamic [B,T,H,W,3] coordinates require an explicit input batch shape")
            b, t, n_expected = batch_shape
            if n_expected != 1 or tuple(coords.shape) != (b, t, height, width, 3):
                raise ValueError(
                    f"Dynamic coordinates must be [B,T,N,H,W,3] or [B,T,H,W,3] with N=1, "
                    f"got {tuple(coords.shape)} for batch_shape={batch_shape}"
                )
            return coords.reshape(batch, height, width, 3)
        if coords.ndim == 6:
            if batch_shape is not None and tuple(coords.shape) != (
                batch_shape[0],
                batch_shape[1],
                batch_shape[2],
                height,
                width,
                3,
            ):
                raise ValueError(
                    f"Dynamic coordinates must be [B,T,N,H,W,3], got {tuple(coords.shape)} "
                    f"for batch_shape={batch_shape}, grid=({height},{width})"
                )
            if batch_shape is None and coords.shape[0] * coords.shape[1] * coords.shape[2] != batch:
                raise ValueError(f"Dynamic coordinates {tuple(coords.shape)} do not match batch={batch}")
            return coords.reshape(batch, height, width, 3)
        raise ValueError(f"Unsupported coordinates shape: {tuple(coords.shape)}")

    def _flatten_coordinate_mask(
        self,
        coordinate_mask: torch.Tensor,
        batch: int,
        n: int,
        height: int,
        width: int,
        device,
        batch_shape: tuple[int, int, int] | None,
    ) -> torch.Tensor:
        mask = torch.as_tensor(coordinate_mask, device=device, dtype=torch.bool)
        if mask.ndim >= 1 and mask.shape[-1] == 1 and mask.ndim in (4, 5, 6):
            mask = mask[..., 0]
        if mask.ndim == 2:
            if tuple(mask.shape) != (height, width):
                raise ValueError(f"Static coordinate mask must be [{height},{width}], got {tuple(mask.shape)}")
            return mask.unsqueeze(0).expand(batch, -1, -1)
        if mask.ndim == 3:
            if tuple(mask.shape[1:]) != (height, width):
                raise ValueError(f"Static coordinate mask must be [N,{height},{width}], got {tuple(mask.shape)}")
            if mask.shape[0] == 1:
                return mask.expand(batch, -1, -1)
            if mask.shape[0] == batch:
                return mask
            if mask.shape[0] == n:
                if batch % n != 0:
                    raise ValueError(f"Batch size {batch} is not divisible by coordinate mask pad count {n}")
                return mask.unsqueeze(0).expand(batch // n, -1, -1, -1).reshape(batch, height, width)
            if batch_shape is not None and batch_shape[2] == mask.shape[0]:
                if batch % batch_shape[2] != 0:
                    raise ValueError(
                        f"Batch size {batch} is not divisible by coordinate mask pad count {batch_shape[2]}"
                    )
                return mask.unsqueeze(0).expand(batch // batch_shape[2], -1, -1, -1).reshape(batch, height, width)
            raise ValueError(
                f"Static coordinate mask shape {tuple(mask.shape)} cannot match batch={batch}, pads={n}, "
                f"grid=({height},{width})"
            )
        if mask.ndim == 4:
            if batch_shape is None or batch_shape[2] != 1:
                raise ValueError("Dynamic [B,T,H,W] coordinate masks require an input batch shape with N=1")
            b, t, _ = batch_shape
            if tuple(mask.shape) != (b, t, height, width):
                raise ValueError(
                    f"Coordinate mask must be [B,T,H,W] with N=1, got {tuple(mask.shape)} for batch_shape={batch_shape}"
                )
            return mask.reshape(batch, height, width)
        if mask.ndim == 5:
            if batch_shape is not None and tuple(mask.shape) != (
                batch_shape[0],
                batch_shape[1],
                batch_shape[2],
                height,
                width,
            ):
                raise ValueError(
                    f"Coordinate mask must be [B,T,N,H,W], got {tuple(mask.shape)} "
                    f"for batch_shape={batch_shape}, grid=({height},{width})"
                )
            if batch_shape is None and mask.shape[0] * mask.shape[1] * mask.shape[2] != batch:
                raise ValueError(f"Coordinate mask {tuple(mask.shape)} does not match batch={batch}")
            return mask.reshape(batch, height, width)
        raise ValueError(f"Unsupported coordinate mask shape: {tuple(mask.shape)}")

    def _masked_coordinate_features(
        self,
        coords: torch.Tensor,
        mask: torch.Tensor,
        pads: int | None = None,
    ) -> torch.Tensor:
        features = self._position_features(coords, pads=pads)
        mask_f = mask[:, None, :, :].to(features.dtype)
        features = features * mask_f
        if self.coordinate_mask_channel:
            features = torch.cat((features, mask_f), dim=1)
        return features

    def _coordinate_features_for(
        self,
        batch: int,
        n: int,
        height: int,
        width: int,
        device,
        *,
        coordinates=None,
        coordinate_mask=None,
        batch_shape: tuple[int, int, int] | None = None,
    ) -> torch.Tensor | None:
        if not self.coordinate_concat:
            return None
        if coordinates is not None:
            flat_coords = self._flatten_coordinates(coordinates, batch, n, height, width, device, batch_shape)
            if coordinate_mask is not None:
                flat_mask = self._flatten_coordinate_mask(coordinate_mask, batch, n, height, width, device, batch_shape)
            else:
                flat_mask = torch.ones((batch, height, width), device=device, dtype=torch.bool)
            if not torch.isfinite(flat_coords).all():
                raise ValueError("Dynamic coordinates contain non-finite values")
            return self._masked_coordinate_features(flat_coords, flat_mask, pads=n)
        if (height, width) != (9, 8) or self.coordinate_grid is None:
            return torch.zeros(batch, self.coordinate_feature_channels, height, width, device=device)
        features = self._position_features(self.coordinate_grid.to(device))
        if n == 1:
            features = features[:1].expand(batch, -1, -1, -1)
        elif n == features.shape[0]:
            if batch % n != 0:
                raise ValueError(f"Batch size {batch} is not divisible by pad count {n}")
            b_t = batch // n
            features = (
                features.unsqueeze(0).expand(b_t, -1, -1, -1, -1).reshape(batch, features.shape[1], height, width)
            )
        else:
            return torch.zeros(batch, self.coordinate_feature_channels, height, width, device=device)
        if coordinate_mask is not None:
            flat_mask = self._flatten_coordinate_mask(coordinate_mask, batch, n, height, width, device, batch_shape)
            base = features[:, : self.coordinate_base_channels]
            mask_f = flat_mask[:, None, :, :].to(base.dtype)
            base = base * mask_f
            if self.coordinate_mask_channel:
                return torch.cat((base, mask_f), dim=1)
            return base
        if self.coordinate_mask_channel:
            mask_f = torch.ones((batch, 1, height, width), device=device, dtype=features.dtype)
            return torch.cat((features, mask_f), dim=1)
        return features

    def _token_address_stats(
        self,
        coordinates,
        *,
        batch: int,
        time: int,
        pads: int,
        height: int,
        width: int,
        device,
    ) -> torch.Tensor:
        """Return per-token coordinate mean/std summaries [B,T,N,6]."""
        zeros = torch.zeros(batch, time, pads, 6, device=device, dtype=torch.float32)
        coords = None
        if coordinates is not None:
            coords = torch.as_tensor(coordinates, device=device, dtype=torch.float32)
        elif self.coordinate_grid is not None:
            coords = self.coordinate_grid.to(device=device, dtype=torch.float32)
        if coords is None:
            return zeros
        if coords.ndim == 3:
            coords = coords.unsqueeze(0)
        if coords.ndim == 4:
            if tuple(coords.shape[1:]) != (height, width, 3):
                return zeros
            stats = torch.cat((coords.mean(dim=(1, 2)), coords.std(dim=(1, 2), unbiased=False)), dim=-1)
            if stats.shape[0] == 1:
                stats = stats.expand(pads, 6)
            elif pads == 1 and stats.shape[0] > 1:
                stats = stats[:1]
            elif stats.shape[0] != pads:
                return zeros
            return stats[None, None].expand(batch, time, pads, 6)
        if coords.ndim == 5:
            if (
                pads != 1
                or coords.shape[0] != batch
                or coords.shape[1] != time
                or tuple(coords.shape[2:4]) != (height, width)
                or coords.shape[4] != 3
            ):
                return zeros
            stats = torch.cat((coords.mean(dim=(2, 3)), coords.std(dim=(2, 3), unbiased=False)), dim=-1)
            return stats[:, :, None, :]
        if coords.ndim == 6:
            if (
                tuple(coords.shape[:3]) != (batch, time, pads)
                or tuple(coords.shape[3:5]) != (height, width)
                or coords.shape[5] != 3
            ):
                return zeros
            return torch.cat((coords.mean(dim=(3, 4)), coords.std(dim=(3, 4), unbiased=False)), dim=-1)
        return zeros

    def _token_address_embedding(
        self,
        coordinates,
        *,
        batch: int,
        time: int,
        pads: int,
        height: int,
        width: int,
        device,
    ) -> torch.Tensor:
        """Fixed sinusoidal address for time, finger/pad id and local xyz stats."""
        stats = self._token_address_stats(
            coordinates,
            batch=batch,
            time=time,
            pads=pads,
            height=height,
            width=width,
            device=device,
        )
        time_values = torch.linspace(0.0, 1.0, time, device=device, dtype=torch.float32)
        pad_values = torch.linspace(0.0, 1.0, pads, device=device, dtype=torch.float32)
        time_grid = time_values.view(1, time, 1, 1).expand(batch, time, pads, 1)
        pad_grid = pad_values.view(1, 1, pads, 1).expand(batch, time, pads, 1)
        scalars = torch.cat(
            (
                time_grid,
                pad_grid,
                stats / self.coordinate_length_scale_m,
            ),
            dim=-1,
        )
        num_frequencies = max(1, self.output_dim // (2 * scalars.shape[-1]))
        fraction = torch.linspace(0.0, 1.0, num_frequencies, device=device, dtype=torch.float32)
        frequencies = self.token_address_max_frequency**fraction
        angles = scalars.unsqueeze(-1) * (math.pi * frequencies)
        embedding = torch.cat((angles.sin(), angles.cos()), dim=-1).reshape(batch, time, pads, -1)
        if embedding.shape[-1] < self.output_dim:
            embedding = functional.pad(embedding, (0, self.output_dim - embedding.shape[-1]))
        else:
            embedding = embedding[..., : self.output_dim]
        return embedding

    def _apply_token_address(
        self,
        tokens: torch.Tensor,
        coordinates,
        *,
        batch: int,
        time: int,
        pads: int,
        height: int,
        width: int,
    ) -> torch.Tensor:
        if not self.token_address_encoding or self.token_address_scale == 0.0:
            return tokens
        address = self._token_address_embedding(
            coordinates,
            batch=batch,
            time=time,
            pads=pads,
            height=height,
            width=width,
            device=tokens.device,
        ).to(device=tokens.device, dtype=tokens.dtype)
        token_rms = tokens.detach().float().square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-4)
        return tokens + self.token_address_scale * token_rms.to(dtype=tokens.dtype) * address

    def encode_frames(self, x: torch.Tensor, coordinate_features: torch.Tensor | None = None) -> torch.Tensor:
        """Encode [B,H,W,C] or [B,H,W] frames to [B,D]."""
        if x.ndim == 3:
            x = x.unsqueeze(-1)
        if x.ndim != 4 or x.shape[-1] not in (1, 3):
            raise ValueError(f"Expected [B,H,W,1|3], got {tuple(x.shape)}")
        x = x.float()
        if x.shape[-1] == 1:
            x = torch.cat((torch.zeros_like(x), torch.zeros_like(x), x), dim=-1)
        x = x.permute(0, 3, 1, 2)
        b, channels, height, width = x.shape
        fraction = torch.linspace(0, 1, self.fourier_dim // 2, device=x.device, dtype=torch.float32)
        periods = self.min_period * (self.max_period / self.min_period) ** fraction
        scale = (2 * torch.pi) / periods
        phase = x.reshape(b, channels, height * width).unsqueeze(-1) * scale
        encoded = torch.cat((phase.sin(), phase.cos()), dim=-1)
        encoded = encoded.permute(0, 1, 3, 2).reshape(b, channels * self.fourier_dim, height, width)
        feature = torch.cat((x, encoded), dim=1)
        if coordinate_features is not None:
            feature = torch.cat((feature, coordinate_features.float()), dim=1)
        for layer in self.cnn:
            if isinstance(layer, nn.MaxPool2d):
                base_kernel = layer.kernel_size if isinstance(layer.kernel_size, tuple) else (layer.kernel_size,) * 2
                base_stride = layer.stride if isinstance(layer.stride, tuple) else (layer.stride,) * 2
                kernel = tuple(min(size, extent) for size, extent in zip(base_kernel, feature.shape[-2:], strict=True))
                stride = tuple(min(size, extent) for size, extent in zip(base_stride, feature.shape[-2:], strict=True))
                feature = functional.max_pool2d(
                    feature,
                    kernel_size=kernel,
                    stride=stride,
                    padding=layer.padding,
                    dilation=layer.dilation,
                    ceil_mode=layer.ceil_mode,
                )
            else:
                feature = layer(feature)
        if feature.shape[-2:] != (4, 4):
            feature = functional.adaptive_avg_pool2d(feature, (4, 4))
        return self.proj(feature)

    def forward(
        self,
        x: torch.Tensor,
        coordinates=None,
        force_channel_mask=None,
        num_pads: int | None = None,
        coordinate_mask=None,
    ) -> torch.Tensor:
        if x.ndim in (3, 4):
            batch = x.shape[0]
            frames = x.unsqueeze(-1) if x.ndim == 3 else x
            height, width = frames.shape[1:3]
            n = 1 if num_pads is None else int(num_pads)
            if n < 1:
                raise ValueError(f"num_pads must be positive, got {n}")
            batch_shape = (batch // n, 1, n) if n > 1 and batch % n == 0 else (batch, 1, 1)
            return self.encode_frames(
                x,
                self._coordinate_features_for(
                    batch,
                    n,
                    height,
                    width,
                    x.device,
                    coordinates=coordinates,
                    coordinate_mask=coordinate_mask,
                    batch_shape=batch_shape,
                ),
            )
        if x.ndim == 5:
            # A 5-D input represents one tactile grid per sample: [B,T,H,W,C].
            # Treat it as N=1 so the temporal mixer has the same contract as
            # policy fine-tuning, which supplies [B,T,N,H,W,C].
            b, t = x.shape[:2]
            frames = x.reshape(b * t, *x.shape[2:])
            mask = (
                None
                if force_channel_mask is None
                else torch.as_tensor(force_channel_mask, device=x.device, dtype=torch.bool)
            )
            if (
                mask is not None
                and x.shape[-1] == 1
                and mask.ndim == x.ndim
                and mask.shape[:-1] == x.shape[:-1]
                and mask.shape[-1] == 3
            ):
                # Scalar tactile arrays encode only local-normal Fz; the mask
                # still carries the common XYZ availability contract.
                mask = mask[..., 2:3]
                try:
                    frames = frames.masked_fill(~torch.broadcast_to(mask, x.shape).reshape_as(frames), 0)
                except RuntimeError as exc:
                    raise ValueError(
                        f"force_channel_mask {tuple(mask.shape)} cannot broadcast to input {tuple(x.shape)}"
                    ) from exc
            coordinate_features = self._coordinate_features_for(
                b * t,
                1,
                frames.shape[1],
                frames.shape[2],
                frames.device,
                coordinates=coordinates,
                coordinate_mask=coordinate_mask,
                batch_shape=(b, t, 1),
            )
            tokens = self.encode_frames(frames, coordinate_features).reshape(b, t, 1, self.output_dim)
            tokens = self._apply_token_address(
                tokens,
                coordinates,
                batch=b,
                time=t,
                pads=1,
                height=frames.shape[1],
                width=frames.shape[2],
            )
            return self.temporal(tokens) if self.temporal is not None else tokens
        if x.ndim != 6:
            raise ValueError(f"Expected [B,T,H,W,C] or [B,T,N,H,W,C], got {tuple(x.shape)}")
        b, t, n = x.shape[:3]
        frames = x.reshape(b * t * n, *x.shape[3:])
        mask = (
            None
            if force_channel_mask is None
            else torch.as_tensor(force_channel_mask, device=x.device, dtype=torch.bool)
        )
        if mask is not None:
            if x.shape[-1] == 1 and mask.ndim == x.ndim and mask.shape[:-1] == x.shape[:-1] and mask.shape[-1] == 3:
                # Scalar tactile arrays encode only local-normal Fz; the mask
                # still carries the common XYZ availability contract.
                mask = mask[..., 2:3]
            try:
                frames = frames.masked_fill(~torch.broadcast_to(mask, x.shape).reshape_as(frames), 0)
            except RuntimeError as exc:
                raise ValueError(
                    f"force_channel_mask {tuple(mask.shape)} cannot broadcast to input {tuple(x.shape)}"
                ) from exc
        coordinate_features = self._coordinate_features_for(
            b * t * n,
            n,
            frames.shape[1],
            frames.shape[2],
            frames.device,
            coordinates=coordinates,
            coordinate_mask=coordinate_mask,
            batch_shape=(b, t, n),
        )
        tokens = self.encode_frames(frames, coordinate_features).reshape(b, t, n, self.output_dim)
        tokens = self._apply_token_address(
            tokens,
            coordinates,
            batch=b,
            time=t,
            pads=n,
            height=frames.shape[1],
            width=frames.shape[2],
        )
        return self.temporal(tokens) if self.temporal is not None else tokens
