"""Causal, per-finger numerical force tokenizers."""

from torch import nn
import torch.nn.functional as functional

SEQUENCE_ENCODERS = ("mlp", "cnn", "conv3d", "cnn_gru", "cnn_tcn", "history_mlp", "conv3d_history", "cnn_tcn_history")
TEMPORAL_ENCODERS = ("conv3d", "cnn_gru", "cnn_tcn", "history_mlp", "conv3d_history", "cnn_tcn_history")


class ForceSequenceEncoder(nn.Module):
    """Map [B,T,N,9,8,3] to [B,T,N,D], without mixing fingers or future frames."""

    def __init__(self, kind, output_dim, width=32, latent_dim=64, history=32):
        super().__init__()
        if kind not in SEQUENCE_ENCODERS or min(width, latent_dim, output_dim) < 1:
            raise ValueError("Invalid force sequence encoder configuration")
        self.kind = kind
        self.history = history
        if kind in ("mlp", "history_mlp"):
            input_dim = 216 * history if kind == "history_mlp" else 216
            self.spatial = nn.Sequential(nn.Flatten(), nn.Linear(input_dim, 128), nn.GELU(), nn.Linear(128, latent_dim))
        elif kind in ("conv3d", "conv3d_history"):
            dilations = (1, 2, 4, 8, 16) if kind == "conv3d_history" else (1, 1)
            self.convolutions = nn.ModuleList(
                nn.Conv3d(3 if i == 0 else width, width, 3, dilation=(d, 1, 1)) for i, d in enumerate(dilations)
            )
            self.spatial_projection = nn.Linear(width * 6, latent_dim)
        else:
            self.spatial = nn.Sequential(
                nn.Conv2d(3, width, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(width, width, 3, padding=1),
                nn.GELU(),
                nn.AdaptiveAvgPool2d((3, 2)),
                nn.Flatten(),
                nn.Linear(width * 6, latent_dim),
                nn.GELU(),
            )
            if kind == "cnn_gru":
                self.temporal = nn.GRU(latent_dim, latent_dim, batch_first=True)
            elif kind in ("cnn_tcn", "cnn_tcn_history"):
                dilations = (1, 2, 4, 8, 16) if kind == "cnn_tcn_history" else (1, 2, 4)
                self.temporal = nn.ModuleList([nn.Conv1d(latent_dim, latent_dim, 3, dilation=d) for d in dilations])
        self.output = nn.Linear(latent_dim, output_dim)

    def forward(self, values):
        if values.ndim != 6 or tuple(values.shape[3:]) != (9, 8, 3):
            raise ValueError(f"Expected [B,T,N,9,8,3], got {tuple(values.shape)}")
        b, t, n = values.shape[:3]
        values = values.to(self.output.weight.dtype)
        if self.kind == "history_mlp":
            z = values.permute(0, 2, 1, 3, 4, 5).reshape(b * n, t, 216)
            # Each output uses an ordered, left-padded window ending at that time.
            z = functional.pad(z, (0, 0, self.history - 1, 0)).unfold(1, self.history, 1)
            z = z.permute(0, 1, 3, 2).reshape(b * n * t, self.history * 216)
            z = self.spatial(z)
        elif self.kind in ("conv3d", "conv3d_history"):
            z = values.permute(0, 2, 5, 1, 3, 4).reshape(b * n, 3, t, 9, 8)
            for layer in self.convolutions:
                # Only left temporal padding. Spatial padding is symmetric.
                z = functional.gelu(layer(functional.pad(z, (1, 1, 1, 1, 2 * layer.dilation[0], 0))))
            z = z.permute(0, 2, 1, 3, 4).reshape(b * n * t, -1, 9, 8)
            z = self.spatial_projection(functional.adaptive_avg_pool2d(z, (3, 2)).flatten(1))
        else:
            z = values.permute(0, 2, 1, 5, 3, 4).reshape(b * n * t, 3, 9, 8)
            z = self.spatial(z)
        z = z.reshape(b * n, t, -1)
        if self.kind == "cnn_gru":
            z = self.temporal(z)[0]
        elif self.kind in ("cnn_tcn", "cnn_tcn_history"):
            z = z.transpose(1, 2)
            for layer in self.temporal:
                z = z + functional.gelu(layer(functional.pad(z, (2 * layer.dilation[0], 0))))
            z = z.transpose(1, 2)
        return self.output(z).reshape(b, n, t, -1).transpose(1, 2)
