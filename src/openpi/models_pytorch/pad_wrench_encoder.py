"""Causal temporal residual for independently encoded pad wrench tokens."""

import torch
from torch import nn
import torch.nn.functional


class PadWrenchMLPV2(nn.Module):
    """Progressive per-frame MLP for six-axis wrench values."""

    def __init__(self, token_dim: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(6, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, token_dim),
        )

    def forward(self, values):
        if values.shape[-1] != 6:
            raise ValueError(f"Expected wrench values with 6 channels, got {values.shape}")
        return self.layers(values.float())


class PadWrenchMLPTCN(nn.Module):
    """Progressive wrench MLP followed by a causal residual temporal branch."""

    def __init__(self, token_dim: int, width: int = 256):
        super().__init__()
        self.frame_encoder = nn.Sequential(
            nn.Linear(6, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, width),
            nn.LayerNorm(width),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(nn.Conv1d(width, width, 3, dilation=d) for d in (1, 2, 4))
        self.output_projection = nn.Linear(width, token_dim)
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, values, mask):
        batch, time, pads, channels = values.shape
        if channels != 6 or tuple(mask.shape) != (batch, time, pads):
            raise ValueError(f"Expected wrench [B,T,F,6] and mask [B,T,F], got {values.shape}, {mask.shape}")
        hidden = self.frame_encoder(values.float())
        hidden = torch.where(mask[..., None], hidden, 0).permute(0, 2, 3, 1).flatten(0, 1)
        valid = mask.permute(0, 2, 1).reshape(batch * pads, 1, time)
        for block in self.blocks:
            update = block(torch.nn.functional.pad(hidden, (2 * block.dilation[0], 0)))
            hidden = hidden + torch.nn.functional.gelu(update)
            hidden = hidden * valid.to(hidden.dtype)
        output = self.output_projection(hidden.transpose(1, 2))
        output = output.reshape(batch, pads, time, -1).permute(0, 2, 1, 3)
        return self.scale * output


class PadWrenchFourierCNN(nn.Module):
    """Fourier-lift six-axis wrench values, then causally convolve over time."""

    def __init__(self, token_dim: int, width: int, fourier_dim: int, min_period: float, max_period: float):
        super().__init__()
        self.fourier_dim = fourier_dim
        self.min_period = min_period
        self.max_period = max_period
        fraction = torch.linspace(0.0, 1.0, fourier_dim // 2)
        periods = min_period * (max_period / min_period) ** fraction
        self.register_buffer("scales", 2.0 * torch.pi / periods, persistent=False)
        self.frame_projection = nn.Linear(6 * (fourier_dim + 1), width)
        self.temporal_1 = nn.Conv1d(width, width, kernel_size=3)
        self.temporal_2 = nn.Conv1d(width, width, kernel_size=3)
        self.output_projection = nn.Conv1d(width, token_dim, kernel_size=1)

    def forward(self, values, mask):
        batch, time, pads, channels = values.shape
        if channels != 6 or tuple(mask.shape) != (batch, time, pads):
            raise ValueError(f"Expected wrench [B,T,F,6] and mask [B,T,F], got {values.shape}, {mask.shape}")
        if self.fourier_dim % 2:
            raise ValueError("Wrench Fourier feature dimension must be even")
        value = values.float()
        phase = value[..., None] * self.scales.to(device=values.device, dtype=torch.float32)
        fourier = torch.cat((phase.sin(), phase.cos()), dim=-1).flatten(-2)
        frame_features = self.frame_projection(torch.cat((value, fourier), dim=-1))
        return self.forward_embedded(frame_features, mask)

    def forward_embedded(self, frame_features, mask):
        batch, time, pads, _ = frame_features.shape
        if tuple(mask.shape) != (batch, time, pads):
            raise ValueError(f"Expected mask [B,T,F], got {mask.shape}")
        hidden = torch.where(mask[..., None], frame_features, 0).permute(0, 2, 3, 1).flatten(0, 1)
        valid = mask.permute(0, 2, 1).reshape(batch * pads, 1, time)
        hidden = torch.nn.functional.gelu(self.temporal_1(torch.nn.functional.pad(hidden, (2, 0))))
        hidden = hidden * valid.to(hidden.dtype)
        hidden = torch.nn.functional.gelu(self.temporal_2(torch.nn.functional.pad(hidden, (2, 0))))
        hidden = hidden * valid.to(hidden.dtype)
        hidden = self.output_projection(hidden)
        hidden = hidden * valid.to(hidden.dtype)
        return hidden.reshape(batch, pads, -1, time).permute(0, 3, 1, 2)


class PadWrenchTemporalResidual(nn.Module):
    def __init__(self, token_dim: int, width: int):
        super().__init__()
        self.input_proj = nn.Linear(token_dim, width)
        self.blocks = nn.ModuleList(nn.Conv1d(width, width, 3, dilation=d) for d in (1, 2, 4))
        self.output_proj = nn.Linear(width, token_dim)
        self.scale = nn.Parameter(torch.tensor(0.01))

    def forward(self, tokens, mask):
        batch, time, pads, _ = tokens.shape
        hidden = self.input_proj(tokens)
        hidden = torch.where(mask[..., None], hidden, 0).permute(0, 2, 3, 1).flatten(0, 1)
        valid = mask.permute(0, 2, 1).reshape(batch * pads, 1, time)
        for block in self.blocks:
            hidden = hidden + torch.nn.functional.gelu(
                block(torch.nn.functional.pad(hidden, (2 * block.dilation[0], 0)))
            )
            hidden = torch.where(valid, hidden, 0)
        hidden = hidden.reshape(batch, pads, -1, time).permute(0, 3, 1, 2)
        return tokens + self.scale * self.output_proj(hidden)
