import json
import logging
import math
import pathlib

import safetensors
import safetensors.torch
import torch
import torch.nn as nn

from openpi.models_pytorch.ftp1_model_config import FTP1TactileTokenizerConfig
from openpi.models_pytorch.model_utils import get_safe_dtype
from openpi.models_pytorch.t3_tactile_encoder import T3SharedChunkConfig
from openpi.models_pytorch.t3_tactile_encoder import T3TactileEncoderConfig
from openpi.models_pytorch.t3_tactile_encoder import TransformerTrunk
from openpi.models_pytorch.t3_tactile_encoder import ViTEncoder
from openpi.tactile_identity import build_tactile_sensor_type_shape_key_from_config
from openpi.tactile_identity import canonicalize_tactile_encoder_type
from openpi.tactile_identity import canonicalize_tactile_sensor_name
from openpi.tactile_identity import get_tactile_encoder_shape_from_config_shape
from openpi.tactile_identity import get_tactile_encoder_shape_from_data_shape


class FourierStateEncoder(nn.Module):
    def __init__(self, state_dim, output_dim, fourier_dim=8, min_period=1e-3, max_period=1.0):
        """Fourier State Encoder.

        Args:
            state_dim: Dimension of input state
            output_dim: Dimension of output embedding
            fourier_dim: Dimension of Fourier encoding for each state dimension
            min_period: Minimum period for Fourier encoding
            max_period: Maximum period for Fourier encoding
        """
        super().__init__()
        self.state_dim = state_dim
        self.output_dim = output_dim
        self.fourier_dim = fourier_dim
        self.min_period = min_period
        self.max_period = max_period

        # MLP to map concatenated [state, fourier_encoding] to output_dim
        # Input: state_dim + state_dim * fourier_dim
        # Output: output_dim
        self.mlp = nn.Sequential(
            nn.Linear(state_dim + state_dim * fourier_dim, output_dim * 2),
            nn.GELU(),
            nn.Linear(output_dim * 2, output_dim * 2),
            nn.GELU(),
            nn.Linear(output_dim * 2, output_dim),
        )

    def _fourier_encode(self, x, dimension, min_period, max_period):
        """Apply Fourier encoding to a tensor.

        Args:
            x: (B, T, state_dim) or (B, state_dim) tensor
            dimension: Dimension of Fourier encoding
            min_period: Minimum period
            max_period: Maximum period

        Returns:
            (B, T, state_dim, dimension) or (B, state_dim, dimension) tensor (same shape as input with added dimension)
        """
        if dimension % 2 != 0:
            raise ValueError(f"dimension ({dimension}) must be divisible by 2")

        device = x.device
        dtype = get_safe_dtype(torch.float32, device.type)

        # Create frequency bands
        fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=device)
        period = min_period * (max_period / min_period) ** fraction

        # Compute scaling factor: 1 / period * 2 * pi
        scaling_factor = 1.0 / period * 2 * math.pi  # (dimension // 2,)

        # Apply to each dimension of state
        # x shape: (B, T, state_dim) or (B, state_dim)
        # scaling_factor shape: (dimension // 2,)
        # We need to broadcast: x.unsqueeze(-1) * scaling_factor
        # (B, T, D) -> (B, T, D, dimension // 2)
        # (B, D) -> (B, D, dimension // 2)
        sin_input = (
            x.unsqueeze(-1) * scaling_factor
        )  # (B, T, state_dim, dimension // 2) or (B, state_dim, dimension // 2)

        # Concatenate sin and cos
        fourier_enc = torch.cat(
            [torch.sin(sin_input), torch.cos(sin_input)], dim=-1
        )  # (B, T, state_dim, dimension) or (B, state_dim, dimension)

        return fourier_enc

    def forward(self, state):
        """Forward pass.

        Args:
            state: (B, T, state_dim) tensor

        Returns:
            (B, T, output_dim) tensor
        """
        # Apply Fourier encoding to each dimension of state
        # Shape: (B, T, state_dim) -> (B, T, state_dim, fourier_dim)
        fourier_enc = self._fourier_encode(state, self.fourier_dim, self.min_period, self.max_period)

        # Flatten Fourier encoding: (B, T, state_dim, fourier_dim) -> (B, T, state_dim * fourier_dim)
        fourier_enc_flat = fourier_enc.reshape(state.shape[0], state.shape[1], -1)

        # Concatenate original state and Fourier encoding
        # Shape: (B, T, state_dim + state_dim * fourier_dim)
        # Note: fourier_enc_flat is float64 (for precision in Fourier encoding), state might be float32
        combined = torch.cat([state, fourier_enc_flat], dim=2)

        # Convert to float32 after normalization (Fourier encoding is a form of normalization)
        # This ensures all normalized data is float32, as required
        combined = combined.to(dtype=torch.float32)

        # Pass through MLP
        # Shape: (B, T, state_dim + state_dim * fourier_dim) -> (B, T, output_dim)
        output = self.mlp(combined.reshape(-1, combined.shape[-1])).reshape(state.shape[0], state.shape[1], -1)

        return output


class MatrixCNNEncoder(nn.Module):
    """Simple CNN encoder for small matrix data (H, W) or (H, W, D).
    First applies Fourier encoding to expand D dimension to D2, then applies CNN."""

    def __init__(
        self,
        input_shape: tuple[int, ...],
        output_dim: int,
        num_layers: int = 2,
        fourier_dim: int = 8,
        min_period: float = 1e-3,
        max_period: float = 1.0,
    ):
        """
        Args:
            input_shape: (H, W) or (H, W, D) shape
            output_dim: Output token dimension
            hidden_dim: Hidden dimension for CNN layers
            num_layers: Number of CNN layers
            fourier_dim: Dimension of Fourier encoding for each D dimension
            min_period: Minimum period for Fourier encoding
            max_period: Maximum period for Fourier encoding
        """
        super().__init__()
        hidden_dim = output_dim * 2
        self.input_shape = input_shape
        self.fourier_dim = fourier_dim
        self.min_period = min_period
        self.max_period = max_period

        # Determine input channels (D dimension)
        if len(input_shape) == 2:
            # (H, W) -> treat as (1, H, W), will expand to (fourier_dim, H, W)
            d_dim = 1
            h, w = input_shape
        else:  # len(input_shape) == 3
            # (H, W, D) -> will expand to (D * fourier_dim, H, W)
            d_dim = input_shape[2]
            h, w = input_shape[0], input_shape[1]

        self.d_dim = d_dim

        # After Fourier encoding, we concatenate original and Fourier encoding
        # So expanded_channels = d_dim (original) + d_dim * fourier_dim (Fourier encoding)
        expanded_channels = d_dim + d_dim * fourier_dim

        # Build CNN layers (input is now expanded_channels after Fourier encoding)
        layers = []
        current_channels = expanded_channels
        current_h, current_w = h, w

        for _ in range(num_layers):
            # Conv layer
            layers.append(nn.Conv2d(current_channels, hidden_dim, kernel_size=3, padding=1, stride=1))
            layers.append(nn.GELU())

            # Optional pooling for larger matrices
            if current_h > 4 or current_w > 4:
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
                current_h = current_h // 2
                current_w = current_w // 2

            current_channels = hidden_dim

        self.cnn = nn.Sequential(*layers)

        # Calculate flattened size after CNN
        # Run a dummy forward to get output size
        with torch.no_grad():
            dummy_input = torch.zeros(1, expanded_channels, h, w)
            dummy_output = self.cnn(dummy_input)
            flattened_size = dummy_output.numel() // dummy_output.shape[0]

        # Final projection to output_dim
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened_size, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )

    def _fourier_encode(self, x, dimension, min_period, max_period):
        """Apply Fourier encoding to the D dimension of a matrix.

        Args:
            x: (B, D, H, W) tensor
            dimension: Dimension of Fourier encoding for each D dimension
            min_period: Minimum period
            max_period: Maximum period

        Returns:
            (B, D * dimension, H, W) tensor
        """
        if dimension % 2 != 0:
            raise ValueError(f"dimension ({dimension}) must be divisible by 2")

        device = x.device
        dtype = get_safe_dtype(torch.float32, device.type)

        B, D, H, W = x.shape

        # Create frequency bands
        fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=device)
        period = min_period * (max_period / min_period) ** fraction

        # Compute scaling factor: 1 / period * 2 * pi
        scaling_factor = 1.0 / period * 2 * math.pi  # (dimension // 2,)

        # Apply to each D dimension
        # x shape: (B, D, H, W)
        # Reshape to (B, D, H*W) for easier processing
        x_flat = x.reshape(B, D, H * W)  # (B, D, H*W)

        # Apply Fourier encoding: (B, D, H*W) -> (B, D, H*W, dimension // 2)
        sin_input = x_flat.unsqueeze(-1) * scaling_factor  # (B, D, H*W, dimension // 2)

        # Concatenate sin and cos: (B, D, H*W, dimension // 2) -> (B, D, H*W, dimension)
        fourier_enc = torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=-1)  # (B, D, H*W, dimension)

        # Reshape: (B, D, H*W, dimension) -> (B, D, dimension, H*W) -> (B, D * dimension, H, W)
        fourier_enc = fourier_enc.permute(0, 1, 3, 2).reshape(B, D * dimension, H, W)

        return fourier_enc

    def forward(self, x: torch.Tensor, coordinate_grid=None) -> torch.Tensor:
        """
        Args:
            x: (B, H, W) or (B, H, W, D) or (B, D, H, W) tensor
        Returns:
            (B, output_dim) tensor
        """
        # Ensure input is (B, D, H, W)
        if x.dim() == 3:
            # (B, H, W) -> (B, 1, H, W)
            x = x.unsqueeze(1)
        elif x.dim() == 4:
            # Check if it's (B, H, W, D) or (B, D, H, W)
            # If last dimension matches expected D dimension, it's (B, H, W, D)
            if x.shape[-1] == self.d_dim and len(self.input_shape) == 3:
                # (B, H, W, D) -> (B, D, H, W)
                x = x.permute(0, 3, 1, 2)
            # Otherwise assume it's already (B, D, H, W)
        else:
            raise ValueError(f"Unexpected input shape: {x.shape}")

        # Now x is (B, D, H, W)
        B, D, H, W = x.shape
        assert self.d_dim == D, f"Expected D={self.d_dim}, got {D}"

        # Apply Fourier encoding: (B, D, H, W) -> (B, D * fourier_dim, H, W)
        x_fourier = self._fourier_encode(x, self.fourier_dim, self.min_period, self.max_period)
        x_fourier = x_fourier.to(torch.float32)

        # Concatenate force values and Fourier features along channels.
        x_combined = torch.cat([x, x_fourier], dim=1)  # Concatenate along channel dimension
        x_combined = x_combined.to(torch.float32)

        # CNN: (B, D + D * fourier_dim, H, W) -> (B, hidden_dim, H', W')
        x = self.cnn(x_combined)

        # Project to output_dim: (B, hidden_dim, H', W') -> (B, output_dim)
        x = self.proj(x)

        return x


class CausalTemporalTokenEncoder(nn.Module):
    """Two-layer causal history mixer matching the native tactile pretrainer."""

    def __init__(self, token_dim: int, num_layers: int = 2, num_heads: int = 8, max_len: int = 9):
        super().__init__()
        if token_dim % num_heads or num_layers < 1 or max_len < 1:
            raise ValueError("Invalid causal temporal encoder dimensions")
        self.token_dim = token_dim
        self.max_len = max_len
        self.pos = nn.Parameter(torch.zeros(1, max_len, token_dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=num_heads,
            dim_feedforward=token_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(token_dim)
        causal = torch.triu(torch.full((max_len, max_len), float("-inf")), diagonal=1)
        self.register_buffer("causal_mask", causal, persistent=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 4:
            raise ValueError(f"Expected [B,T,N,D], got {tuple(tokens.shape)}")
        b, t, n, d = tokens.shape
        if t > self.max_len or d != self.token_dim:
            raise ValueError(f"Expected T <= {self.max_len}, D={self.token_dim}; got {tuple(tokens.shape)}")
        x = tokens.permute(0, 2, 1, 3).reshape(b * n, t, d)
        x = self.encoder(x + self.pos[:, :t], mask=self.causal_mask[:t, :t])
        x = self.norm(x)
        return x.reshape(b, n, t, d).permute(0, 2, 1, 3)


class MatrixCNNCoordinateEncoder(nn.Module):
    """Fourier CNN with opt-in fixed local-coordinate spatial modulation.

    The force frontend remains a regular ``MatrixCNNEncoder``. Coordinates
    modulate a separate force-conditioned residual, preserving the force
    values consumed by the original Fourier encoding.
    ``coordinate_grid`` may be shared ``[9, 8, 3]`` or area-specific
    ``[N, 9, 8, 3]``.
    """

    def __init__(
        self,
        input_shape: tuple[int, ...],
        output_dim: int,
        num_layers: int = 2,
        fourier_dim: int = 8,
        min_period: float = 1e-3,
        max_period: float = 1.0,
        coordinate_grid: torch.Tensor | None = None,
        coordinate_scale: float = 0.01,
        coordinate_length_scale_m: float = 0.01,
    ):
        super().__init__()
        if tuple(input_shape) != (9, 8, 3):
            raise ValueError(f"fourier_cnn_coord requires a 9x8x3 force grid, got {input_shape}")
        if coordinate_grid is None:
            raise ValueError(
                "fourier_cnn_coord requires a geometry-derived coordinate grid; "
                "set matrix_coordinate_grid_path to [9,8,3] or [N,9,8,3] local xyz"
            )
        coordinate_grid = torch.as_tensor(coordinate_grid, dtype=torch.float32)
        if coordinate_grid.ndim == 3:
            coordinate_grid = coordinate_grid.unsqueeze(0)
        if tuple(coordinate_grid.shape[1:]) != (9, 8, 3) or coordinate_grid.shape[0] < 1:
            raise ValueError(
                f"coordinate_grid must have shape [9,8,3] or [N,9,8,3], got {tuple(coordinate_grid.shape)}"
            )
        if not torch.isfinite(coordinate_grid).all():
            raise ValueError("coordinate_grid contains non-finite values")
        self.register_buffer("coordinate_grid", coordinate_grid.clone(), persistent=True)
        # Convert metres to a numerically convenient unit without recentering,
        # so coordinates keep their location in the recorded initial_gelpad_local frame.
        if not math.isfinite(coordinate_length_scale_m) or coordinate_length_scale_m <= 0:
            raise ValueError("coordinate_length_scale_m must be a positive finite number")
        self.coordinate_length_scale_m = float(coordinate_length_scale_m)
        self.coordinate_scale = nn.Parameter(torch.tensor(float(coordinate_scale)))
        hidden = max(8, min(32, output_dim // 8))
        self.coordinate_map = nn.Sequential(
            nn.Conv2d(3 + 3 * fourier_dim, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, 3, kernel_size=1),
        )
        self.residual_proj = nn.Sequential(nn.Flatten(), nn.Linear(3 * 9 * 8, output_dim))
        self.fourier_dim = fourier_dim
        self.min_period = min_period
        self.max_period = max_period

    def _coordinate_fourier(self, coordinates: torch.Tensor) -> torch.Tensor:
        if self.fourier_dim % 2:
            raise ValueError("fourier_dim must be divisible by 2")
        fraction = torch.linspace(
            0.0,
            1.0,
            self.fourier_dim // 2,
            dtype=torch.float32,
            device=coordinates.device,
        )
        # Position frequencies are independent of the force-value periods.
        frequencies = 2.0 ** (fraction * 3)
        angles = coordinates.unsqueeze(-1) * (math.pi * frequencies)
        encoded = torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)
        return encoded.permute(0, 1, 4, 2, 3).flatten(1, 2)

    def forward(self, x: torch.Tensor, force_encoder: MatrixCNNEncoder) -> torch.Tensor:
        if x.ndim != 6 or tuple(x.shape[3:]) != (9, 8, 3):
            raise ValueError(f"Expected [B,T,N,9,8,3], got {tuple(x.shape)}")
        b, t, n = x.shape[:3]
        if self.coordinate_grid.shape[0] not in (1, n):
            raise ValueError(
                f"coordinate_grid has {self.coordinate_grid.shape[0]} areas but input has {n}; "
                "provide [9,8,3] or one grid per tactile area"
            )
        grid = self.coordinate_grid / self.coordinate_length_scale_m
        if grid.shape[0] == 1:
            grid = grid.expand(n, -1, -1, -1)
        grid = grid.to(device=x.device, dtype=torch.float32)
        grid = grid.permute(0, 3, 1, 2).unsqueeze(0).unsqueeze(0).expand(b, t, -1, -1, -1, -1)
        grid = grid.reshape(b * t * n, 3, 9, 8)
        correction = self.coordinate_map(torch.cat((grid, self._coordinate_fourier(grid)), dim=1))
        force = x.to(torch.float32).reshape(b * t * n, 9, 8, 3).permute(0, 3, 1, 2)
        residual = self.residual_proj(force * correction)
        encoded = force_encoder(force.permute(0, 2, 3, 1)) + self.coordinate_scale * residual
        return encoded.reshape(b, t, n, -1)


class MatrixCNNCoordinateConcatEncoder(MatrixCNNEncoder):
    """Fuse metric XYZ features with force Fourier features before spatial CNN.

    Only the first convolution's input width changes. Its force kernels retain
    the original initialization, while coordinate kernels start at zero. This
    gives a force-only initial function without gating coordinate learning.
    """

    def __init__(
        self,
        input_shape,
        output_dim,
        num_layers,
        fourier_dim,
        min_period,
        max_period,
        coordinate_grid,
        coordinate_length_scale_m=0.01,
        coordinate_encoding="fourier",
        coordinate_max_frequency=4.0,
    ):
        if len(input_shape) != 3 or tuple(input_shape[:2]) != (9, 8) or input_shape[2] not in (1, 3):
            raise ValueError("fourier_cnn_coord_concat requires a 9x8 grid with one pressure or three force channels")
        if coordinate_encoding not in ("raw", "fourier"):
            raise ValueError("coordinate_encoding must be raw or fourier")
        if fourier_dim < 2 or fourier_dim % 2:
            raise ValueError("fourier_dim must be positive and even")
        if coordinate_grid is None:
            raise ValueError("fourier_cnn_coord_concat requires a geometry-derived coordinate grid")
        grid = torch.as_tensor(coordinate_grid, dtype=torch.float32)
        if grid.ndim == 3:
            grid = grid.unsqueeze(0)
        if grid.ndim != 4 or tuple(grid.shape[1:]) != (9, 8, 3) or grid.shape[0] < 1:
            raise ValueError("coordinate_grid must be [9,8,3] or [N,9,8,3]")
        if not torch.isfinite(grid).all():
            raise ValueError("coordinate_grid contains non-finite values")
        if not math.isfinite(coordinate_length_scale_m) or coordinate_length_scale_m <= 0:
            raise ValueError("coordinate_length_scale_m must be positive and finite")
        if not math.isfinite(coordinate_max_frequency) or coordinate_max_frequency < 1:
            raise ValueError("coordinate_max_frequency must be finite and at least 1")
        super().__init__(input_shape, output_dim, num_layers, fourier_dim, min_period, max_period)
        self.register_buffer("coordinate_grid", grid.clone(), persistent=True)
        self.coordinate_length_scale_m = float(coordinate_length_scale_m)
        self.coordinate_encoding = coordinate_encoding
        self.coordinate_max_frequency = float(coordinate_max_frequency)
        self.force_channels = input_shape[2]
        self.force_feature_channels = self.force_channels * (1 + fourier_dim)
        self.coordinate_feature_channels = 3 * (1 + fourier_dim) if coordinate_encoding == "fourier" else 3
        original = self.cnn[0]
        # Preserve the RNG state used by downstream module initialization.
        rng_state = torch.get_rng_state()
        fused = nn.Conv2d(
            self.force_feature_channels + self.coordinate_feature_channels,
            original.out_channels,
            kernel_size=3,
            padding=1,
        )
        torch.set_rng_state(rng_state)
        with torch.no_grad():
            fused.weight.zero_()
            fused.weight[:, : self.force_feature_channels].copy_(original.weight)
            fused.bias.copy_(original.bias)
        self.cnn[0] = fused

    def position_features(self, coordinate_grid=None):
        # Uniform units only: retain origin, pad offsets and metric aspect ratio.
        grid = self.coordinate_grid if coordinate_grid is None else coordinate_grid
        grid = (grid / self.coordinate_length_scale_m).permute(0, 3, 1, 2)
        if self.coordinate_encoding == "raw":
            return grid
        fraction = torch.linspace(0, 1, self.fourier_dim // 2, device=grid.device, dtype=torch.float32)
        frequencies = self.coordinate_max_frequency**fraction
        angles = grid.unsqueeze(-1) * (math.pi * frequencies)
        pe = torch.cat((angles.sin(), angles.cos()), dim=-1).permute(0, 1, 4, 2, 3).flatten(1, 2)
        return torch.cat((grid, pe), dim=1)

    def forward(self, x, coordinate_grid=None):
        if x.ndim != 6 or tuple(x.shape[3:]) != (9, 8, self.force_channels):
            raise ValueError(f"Expected [B,T,N,9,8,{self.force_channels}], got {tuple(x.shape)}")
        b, t, n = x.shape[:3]
        if coordinate_grid is None:
            coordinate_grid = self.coordinate_grid
        coordinate_grid = torch.as_tensor(coordinate_grid, device=x.device, dtype=torch.float32)
        if coordinate_grid.ndim == 4:
            if tuple(coordinate_grid.shape[1:]) != (9, 8, 3) or coordinate_grid.shape[0] not in (1, n):
                raise ValueError(f"coordinate grid must be [N,9,8,3], got {tuple(coordinate_grid.shape)}")
            if coordinate_grid.shape[0] == 1 and n != 1:
                coordinate_grid = coordinate_grid.expand(n, -1, -1, -1)
            coordinate_grid = coordinate_grid[None, None].expand(b, t, -1, -1, -1, -1)
        elif coordinate_grid.ndim == 6:
            if tuple(coordinate_grid.shape[:3]) != (b, t, n) or tuple(coordinate_grid.shape[3:]) != (9, 8, 3):
                raise ValueError(f"dynamic coordinate grid must be [B,T,N,9,8,3], got {tuple(coordinate_grid.shape)}")
        else:
            raise ValueError(f"coordinate grid must be [N,9,8,3] or [B,T,N,9,8,3], got {tuple(coordinate_grid.shape)}")
        if not torch.isfinite(coordinate_grid).all():
            raise ValueError("coordinate grid contains non-finite values")
        force = x.float().reshape(b * t * n, 9, 8, self.force_channels).permute(0, 3, 1, 2)
        force_features = torch.cat(
            (
                force,
                self._fourier_encode(
                    force,
                    self.fourier_dim,
                    self.min_period,
                    self.max_period,
                ).float(),
            ),
            dim=1,
        )
        if coordinate_grid.ndim == 6:
            positions = self.position_features(coordinate_grid.reshape(b * t * n, 9, 8, 3))
        else:
            positions = self.position_features(coordinate_grid)
            if positions.shape[0] == 1:
                positions = positions.expand(n, -1, -1, -1)
            positions = (
                positions[None, None]
                .expand(b, t, -1, -1, -1, -1)
                .reshape(b * t * n, self.coordinate_feature_channels, 9, 8)
            )
        fused = torch.cat((force_features, positions), dim=1)
        return self.proj(self.cnn(fused)).reshape(b, t, n, -1)


class SharedImageChunkEncoder(nn.Module):
    """Encapsulates shared_image_chunk_encoder and image_proj together.
    They are always created or not created together.
    """

    def __init__(
        self,
        embed_dim: int,
        token_dim: int,
        shared_chunk_config=None,
        load_t3_pretrained_checkpoint=False,
        cache_t3_pretrained_checkpoint_dir=None,
    ):
        """
        Args:
            embed_dim: Embedding dimension (default 768)
            token_dim: Output token dimension
            shared_chunk_config: T3SharedChunkConfig (uses default if None)
        """
        super().__init__()
        if shared_chunk_config is None:
            shared_chunk_config = T3SharedChunkConfig()

        # Shared image-chunk weights are stored separately from per-sensor T3 checkpoints.
        self.shared_chunk_encoder = TransformerTrunk(
            embed_dim=shared_chunk_config.embed_dim,
            depth=shared_chunk_config.depth,
            num_heads=shared_chunk_config.num_heads,
            mlp_ratio=shared_chunk_config.mlp_ratio,
            pooling_type=shared_chunk_config.pooling_type,
            load_t3_pretrained_checkpoint=load_t3_pretrained_checkpoint,
            cache_t3_pretrained_checkpoint_dir=cache_t3_pretrained_checkpoint_dir,
            tokenizer_name=None,
            sensor_name=None,
        )
        # Create projector from embed_dim to token_dim
        self.image_proj = nn.Linear(shared_chunk_config.embed_dim, token_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tokens: (B, num_patches+1, embed_dim) tensor from ViT encoder
        Returns:
            (B, token_dim) tensor after shared chunk encoding and projection
        """
        # Apply shared chunk encoder: (B, num_patches+1, embed_dim) -> (B, num_patches+1, embed_dim)
        tokens = self.shared_chunk_encoder(tokens)

        # Extract CLS token (index 0): (B, num_patches+1, embed_dim) -> (B, embed_dim)
        tokens_cls = tokens[:, 0, :]  # (B, embed_dim)

        # Project from embed_dim to token_dim: (B, embed_dim) -> (B, token_dim)
        tokens_cls = self.image_proj(tokens_cls)  # (B, token_dim)

        return tokens_cls


class TactileDataEncoder(nn.Module):
    """Encoder for a single tactile data type based on its shape D."""

    def __init__(
        self,
        tokenizer_name,
        sensor_name,
        encoder_type,
        data_shape: tuple[int, ...],
        token_dim: int,
        tokenizer_config=None,
        image_encoder_config=None,
        load_t3_pretrained_checkpoint=False,
        cache_t3_pretrained_checkpoint_dir=None,
    ):
        """
        Args:
            tokenizer_name: Tokenizer name (e.g., "gripper_image_224_224_3") for identification
            sensor_name: Sensor name (e.g., "gripper", "digit", "mini") for T3 pretrained checkpoint loading
            encoder_type: Type of encoder ('binary', 'state', 'image', 'matrix')
            data_shape: Shape of D (e.g., (72,), (1,), (224, 224, 3))
            token_dim: Output token dimension
            tokenizer_config: FTP1TactileTokenizerConfig for encoder parameters
            image_encoder_config: T3TactileEncoderConfig for image encoder (uses default if None)
        """
        super().__init__()
        self.tokenizer_name = tokenizer_name
        self.sensor_name = sensor_name
        self.encoder_type = encoder_type
        self.data_shape = data_shape
        self.token_dim = token_dim
        self.tokenizer_config = tokenizer_config if tokenizer_config is not None else FTP1TactileTokenizerConfig()
        self.load_t3_pretrained_checkpoint = self.tokenizer_config.load_t3_pretrained_checkpoint
        self.cache_t3_pretrained_checkpoint_dir = self.tokenizer_config.cache_t3_pretrained_checkpoint_dir
        input_normalization = self.tokenizer_config.shared4x4_input_normalization
        if input_normalization is not None:
            if self.encoder_type != "matrix" or not self.tokenizer_config.matrix_encoder_type.startswith(
                "fourier_cnn_shared4x4"
            ):
                raise ValueError("Shared-4x4 input normalization requires a shared-4x4 matrix tokenizer")
            policy_mean = torch.as_tensor(input_normalization["policy_mean"], dtype=torch.float32)
            policy_scale = torch.as_tensor(input_normalization["policy_scale"], dtype=torch.float32)
            pretrain_mean = torch.as_tensor(input_normalization["pretrain_mean"], dtype=torch.float32)
            pretrain_scale = torch.as_tensor(input_normalization["pretrain_scale"], dtype=torch.float32)
            if tuple(policy_mean.shape) != tuple(data_shape) or policy_scale.shape != policy_mean.shape:
                raise ValueError("Shared-4x4 policy normalization must match the tactile matrix shape")
            if (
                pretrain_mean.ndim != 2
                or pretrain_mean.shape[-1] != data_shape[-1]
                or pretrain_scale.shape != pretrain_mean.shape
            ):
                raise ValueError("Shared-4x4 pretraining normalization must be [fingertips, channels]")
            if not all(
                torch.isfinite(value).all() for value in (policy_mean, policy_scale, pretrain_mean, pretrain_scale)
            ):
                raise ValueError("Shared-4x4 normalization statistics must be finite")
            if (policy_scale <= 0).any() or (pretrain_scale <= 0).any():
                raise ValueError("Shared-4x4 normalization scales must be positive")
            self.register_buffer("shared4x4_policy_mean", policy_mean)
            self.register_buffer("shared4x4_policy_scale", policy_scale)
            self.register_buffer("shared4x4_pretrain_mean", pretrain_mean)
            self.register_buffer("shared4x4_pretrain_scale", pretrain_scale)

        # Use default config if not provided
        if image_encoder_config is None:
            image_encoder_config = T3TactileEncoderConfig()
        self.image_encoder_config = image_encoder_config

        if self.encoder_type == "binary":
            # D=(1,): Binary embedding (0/1)
            self.embedding = nn.Embedding(2, token_dim)  # 0 and 1
        elif self.encoder_type == "state":
            # D=(d,): Use FourierStateEncoder for better representation
            input_dim = data_shape[0]
            # Use config if provided, otherwise use defaults
            fourier_dim = tokenizer_config.fourier_dim
            min_period = tokenizer_config.fourier_min_period
            max_period = tokenizer_config.fourier_max_period
            self.fourier_encoder = FourierStateEncoder(
                state_dim=input_dim,
                output_dim=token_dim,
                fourier_dim=fourier_dim,
                min_period=min_period,
                max_period=max_period,
            )
        elif self.encoder_type == "matrix":
            # D is matrix shape: (H, W) or (H, W, D)
            # First applies Fourier encoding to expand D dimension, then uses CNN
            # Get config parameters if available, otherwise use defaults
            # Note: hidden_dim is automatically set to output_dim * 2 in MatrixCNNEncoder
            cnn_num_layers = tokenizer_config.cnn_num_layers if tokenizer_config else 2
            fourier_dim = tokenizer_config.fourier_dim if tokenizer_config else 8
            min_period = tokenizer_config.fourier_min_period if tokenizer_config else 1e-3
            max_period = tokenizer_config.fourier_max_period if tokenizer_config else 1.0

            if self.tokenizer_config.matrix_encoder_type in (
                "fourier_cnn_channel_masked",
                "fourier_cnn_coord_concat_channel_masked",
            ):
                from openpi.models_pytorch.masked_matrix_encoder import MaskedMatrixCNNCoordinateConcatEncoder  # noqa: PLC0415
                from openpi.models_pytorch.masked_matrix_encoder import MaskedMatrixCNNEncoder  # noqa: PLC0415

                encoder_class = MaskedMatrixCNNEncoder
                coordinate_grid = None
                if self.tokenizer_config.matrix_encoder_type == "fourier_cnn_coord_concat_channel_masked":
                    encoder_class = MaskedMatrixCNNCoordinateConcatEncoder
                    coordinate_path = self.tokenizer_config.matrix_coordinate_grid_path
                    if coordinate_path:
                        path = pathlib.Path(coordinate_path)
                        if path.suffix == ".npy":
                            import numpy as np  # noqa: PLC0415

                            coordinate_grid = torch.from_numpy(np.load(path))
                        else:
                            coordinate_grid = torch.load(path, map_location="cpu", weights_only=True)
                self.cnn_encoder = encoder_class(
                    input_shape=data_shape,
                    output_dim=token_dim,
                    num_layers=cnn_num_layers,
                    fourier_dim=fourier_dim,
                    min_period=min_period,
                    max_period=max_period,
                    force_channel_mask=self.tokenizer_config.matrix_force_channel_mask,
                    coordinate_grid=coordinate_grid,
                    coordinate_length_scale_m=self.tokenizer_config.matrix_coordinate_length_scale_m,
                    coordinate_encoding=self.tokenizer_config.matrix_coordinate_encoding,
                    coordinate_max_frequency=self.tokenizer_config.matrix_coordinate_max_frequency,
                )
            elif self.tokenizer_config.matrix_encoder_type in (
                "fourier_cnn",
                "fourier_cnn_residual_tcn",
                "fourier_cnn_temporal_transformer",
                "fourier_cnn_shared4x4",
                "fourier_cnn_shared4x4_temporal_transformer",
                "fourier_cnn_shared4x4_no_final_proj",
                "fourier_cnn_shared4x4_temporal_1024_postproj",
            ):
                if self.tokenizer_config.matrix_encoder_type.startswith("fourier_cnn_shared4x4"):
                    from openpi.models_pytorch.shared_pool_fourier_encoder import (  # noqa: PLC0415, I001
                        SharedPoolFourierCNNEncoder,
                    )

                    h_post_temporal_proj = (
                        self.tokenizer_config.matrix_encoder_type == "fourier_cnn_shared4x4_temporal_1024_postproj"
                    )
                    coordinate_grid = None
                    if self.tokenizer_config.matrix_coordinate_concat:
                        coordinate_path = self.tokenizer_config.matrix_coordinate_grid_path
                        if not coordinate_path:
                            raise ValueError("matrix_coordinate_concat requires matrix_coordinate_grid_path")
                        coordinate_file = pathlib.Path(coordinate_path)
                        if not coordinate_file.is_file():
                            raise FileNotFoundError(coordinate_file)
                        if coordinate_file.suffix == ".npy":
                            import numpy as np  # noqa: PLC0415

                            coordinate_grid = torch.from_numpy(np.load(coordinate_file))
                        else:
                            coordinate_grid = torch.load(coordinate_file, map_location="cpu", weights_only=True)
                    self.cnn_encoder = SharedPoolFourierCNNEncoder(
                        input_shape=data_shape,
                        output_dim=1024 if h_post_temporal_proj else token_dim,
                        num_layers=cnn_num_layers,
                        fourier_dim=fourier_dim,
                        min_period=min_period,
                        max_period=max_period,
                        coordinate_grid=coordinate_grid,
                        coordinate_concat=self.tokenizer_config.matrix_coordinate_concat,
                        coordinate_encoding=self.tokenizer_config.matrix_coordinate_encoding,
                        coordinate_length_scale_m=self.tokenizer_config.matrix_coordinate_length_scale_m,
                        coordinate_max_frequency=self.tokenizer_config.matrix_coordinate_max_frequency,
                        coordinate_center=(
                            torch.tensor(self.tokenizer_config.matrix_coordinate_center, dtype=torch.float32)
                            if self.tokenizer_config.matrix_coordinate_center is not None
                            else None
                        ),
                        coordinate_mask_channel=self.tokenizer_config.matrix_coordinate_mask_channel,
                        token_address_encoding=self.tokenizer_config.matrix_token_address_encoding,
                        token_address_scale=self.tokenizer_config.matrix_token_address_scale,
                        token_address_max_frequency=self.tokenizer_config.matrix_token_address_max_frequency,
                        temporal_layers=0,
                        skip_final_proj=(
                            h_post_temporal_proj
                            or self.tokenizer_config.matrix_encoder_type == "fourier_cnn_shared4x4_no_final_proj"
                        ),
                    )
                    self.matrix_encoder_output_dim = 1024 if h_post_temporal_proj else token_dim
                    if h_post_temporal_proj:
                        rng_state = torch.get_rng_state()
                        self.temporal = CausalTemporalTokenEncoder(1024, num_layers=2, max_len=9)
                        torch.set_rng_state(rng_state)
                        self.post_temporal_proj = nn.Linear(1024, token_dim)
                else:
                    self.cnn_encoder = MatrixCNNEncoder(
                        input_shape=data_shape,
                        output_dim=token_dim,
                        num_layers=cnn_num_layers,
                        fourier_dim=fourier_dim,
                        min_period=min_period,
                        max_period=max_period,
                    )
                if self.tokenizer_config.matrix_encoder_type == "fourier_cnn_temporal_transformer":
                    # Preserve RNG state for downstream module initialization.
                    rng_state = torch.get_rng_state()
                    self.temporal = CausalTemporalTokenEncoder(token_dim, num_layers=2, max_len=9)
                    torch.set_rng_state(rng_state)
                if self.tokenizer_config.matrix_encoder_type == "fourier_cnn_shared4x4_temporal_transformer":
                    rng_state = torch.get_rng_state()
                    self.temporal = CausalTemporalTokenEncoder(token_dim, num_layers=2, max_len=9)
                    torch.set_rng_state(rng_state)
                if self.tokenizer_config.matrix_encoder_type == "fourier_cnn_residual_tcn":
                    # Preserve the spatial CNN and checkpoint parameter names.
                    # Temporal mixing is causal and independent for each finger.
                    # Restore RNG state for downstream module initialization.
                    rng_state = torch.get_rng_state()
                    temporal_width = self.tokenizer_config.matrix_temporal_width
                    if temporal_width < 1:
                        raise ValueError("matrix_temporal_width must be positive")
                    self.temporal_in = nn.Linear(token_dim, temporal_width)
                    self.temporal_blocks = nn.ModuleList(
                        nn.Conv1d(temporal_width, temporal_width, kernel_size=3, dilation=dilation)
                        for dilation in (1, 2, 4)
                    )
                    self.temporal_out = nn.Linear(temporal_width, token_dim)
                    self.temporal_scale = nn.Parameter(torch.tensor(0.01))
                    torch.set_rng_state(rng_state)
            elif self.tokenizer_config.matrix_encoder_type in ("fourier_cnn_coord", "fourier_cnn_coord_concat"):
                # Keep the force CNN parameter path (`cnn_encoder.*`) consistent.
                # Coordinate concatenation widens only the first convolution.
                if self.tokenizer_config.matrix_encoder_type == "fourier_cnn_coord":
                    self.cnn_encoder = MatrixCNNEncoder(
                        input_shape=data_shape,
                        output_dim=token_dim,
                        num_layers=cnn_num_layers,
                        fourier_dim=fourier_dim,
                        min_period=min_period,
                        max_period=max_period,
                    )
                coordinate_grid = None
                coordinate_path = self.tokenizer_config.matrix_coordinate_grid_path
                if coordinate_path:
                    path = pathlib.Path(coordinate_path)
                    if not path.is_file():
                        raise FileNotFoundError(f"matrix coordinate grid does not exist: {path}")
                    if path.suffix == ".npy":
                        import numpy as np  # noqa: PLC0415

                        coordinate_grid = torch.from_numpy(np.load(path))
                    else:
                        coordinate_grid = torch.load(path, map_location="cpu", weights_only=True)
                if self.tokenizer_config.matrix_encoder_type == "fourier_cnn_coord_concat":
                    self.cnn_encoder = MatrixCNNCoordinateConcatEncoder(
                        input_shape=data_shape,
                        output_dim=token_dim,
                        num_layers=cnn_num_layers,
                        fourier_dim=fourier_dim,
                        min_period=min_period,
                        max_period=max_period,
                        coordinate_grid=coordinate_grid,
                        coordinate_length_scale_m=self.tokenizer_config.matrix_coordinate_length_scale_m,
                        coordinate_encoding=self.tokenizer_config.matrix_coordinate_encoding,
                        coordinate_max_frequency=self.tokenizer_config.matrix_coordinate_max_frequency,
                    )
                else:
                    rng_state = torch.get_rng_state()
                    self.coordinate_cnn_encoder = MatrixCNNCoordinateEncoder(
                        input_shape=data_shape,
                        output_dim=token_dim,
                        num_layers=cnn_num_layers,
                        fourier_dim=fourier_dim,
                        min_period=min_period,
                        max_period=max_period,
                        coordinate_grid=coordinate_grid,
                        coordinate_scale=self.tokenizer_config.matrix_coordinate_scale,
                        coordinate_length_scale_m=self.tokenizer_config.matrix_coordinate_length_scale_m,
                    )
                    torch.set_rng_state(rng_state)
            else:
                from openpi.models_pytorch.force_sequence_encoder import ForceSequenceEncoder  # noqa: PLC0415

                if tuple(data_shape) != (9, 8, 3):
                    raise ValueError("Alternative force tokenizers require a 9x8x3 force grid")
                self.force_sequence_encoder = ForceSequenceEncoder(
                    self.tokenizer_config.matrix_encoder_type,
                    token_dim,
                    self.tokenizer_config.matrix_encoder_width,
                    self.tokenizer_config.matrix_encoder_latent_dim,
                    history=self.tokenizer_config.matrix_encoder_history,
                )
        elif self.encoder_type == "image":
            # D is image shape: (H, W) or (H, W, 3) or (3, H, W) or (1, H, W) or (H, W, 1)
            # Lightweight Vision Transformer (similar to SigLIP but much smaller)
            if len(data_shape) == 2:
                in_channels = 1
                h, w = data_shape
            else:
                if data_shape[0] == 3:
                    in_channels = 3
                    h, w = data_shape[1], data_shape[2]
                else:
                    in_channels = data_shape[2]
                    h, w = data_shape[0], data_shape[1]

            patch_size = image_encoder_config.patch_size  # Only patch_size needs to be set
            # Ensure patch_size divides image size
            if h % patch_size != 0 or w % patch_size != 0:
                raise ValueError(f"Image size {h}x{w} is not divisible by patch size {patch_size}")

            # Create image encoder instance with default embed_dim (768)
            self.vit_encoder = ViTEncoder(
                tokenizer_name=self.tokenizer_name,
                sensor_name=self.sensor_name,
                img_size=(h, w),
                patch_size=image_encoder_config.patch_size,
                in_chans=in_channels,
                embed_dim=image_encoder_config.encoder_embed_dim,  # Use default 768
                depth=image_encoder_config.encoder_depth,  # Use default 3
                num_heads=image_encoder_config.encoder_heads,  # Use default 12
                mlp_ratio=image_encoder_config.mlp_ratio,  # Use default 4
                load_t3_pretrained_checkpoint=load_t3_pretrained_checkpoint,
                cache_t3_pretrained_checkpoint_dir=cache_t3_pretrained_checkpoint_dir,
            )

        else:
            raise ValueError(f"Unsupported data type: {encoder_type} with data shape: {data_shape}")

    def forward(
        self,
        x: torch.Tensor,
        coordinate_grid=None,
        force_channel_mask=None,
        coordinate_mask=None,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, T, N, *D) tensor
        Returns:
            (B, T, N, token_dim) tensor for all encoder types
        """
        B, T, N = x.shape[:3]
        if self.encoder_type == "matrix" and self.tokenizer_config.matrix_encoder_type in (
            "fourier_cnn_channel_masked",
            "fourier_cnn_coord_concat_channel_masked",
        ):
            return self.cnn_encoder(x, coordinate_grid=coordinate_grid, force_channel_mask=force_channel_mask)
        if force_channel_mask is not None:
            raise ValueError("Runtime axis availability requires a channel-masked matrix encoder")
        if self.encoder_type == "matrix" and isinstance(
            getattr(self, "cnn_encoder", None), MatrixCNNCoordinateConcatEncoder
        ):
            return self.cnn_encoder(x, coordinate_grid=coordinate_grid)
        if self.encoder_type == "matrix" and hasattr(self, "force_sequence_encoder"):
            return self.force_sequence_encoder(x)
        if self.encoder_type == "matrix" and hasattr(self, "coordinate_cnn_encoder"):
            return self.coordinate_cnn_encoder(x, self.cnn_encoder)

        residual_tcn = (
            self.encoder_type == "matrix" and self.tokenizer_config.matrix_encoder_type == "fourier_cnn_residual_tcn"
        )
        h_post_temporal_proj = (
            self.encoder_type == "matrix"
            and self.tokenizer_config.matrix_encoder_type == "fourier_cnn_shared4x4_temporal_1024_postproj"
        )
        temporal_transformer = self.encoder_type == "matrix" and self.tokenizer_config.matrix_encoder_type in (
            "fourier_cnn_temporal_transformer",
            "fourier_cnn_shared4x4_temporal_transformer",
        )

        if self.encoder_type == "binary":
            # Check if values are 0/1
            assert x.shape[-1] == 1, "Binary encoder expects a single channel"
            # Check values are in [0, 1] before converting to long
            x_float = x.squeeze(-1)  # (B, T, N)
            assert (x_float >= (0.0 - 1e-8)).all() and (x_float <= (1.0 + 1e-8)).all(), (
                "Binary encoder expects values in [0, 1]"
            )
            x = x_float.long()  # (B, T, N)
            # Embed: (B, T, N) -> (B, T, N, token_dim)
            tokens = self.embedding(x)
        elif self.encoder_type == "state":
            # Reshape: (B, T, N, D) -> (B*N, T, D)
            # FourierStateEncoder expects (B, T, state_dim), so we need to reshape
            x_reshaped = x.reshape(B * N, T, x.shape[-1])  # (B*N, T, D)
            if x_reshaped.dtype != torch.float32:
                x_reshaped = x_reshaped.to(torch.float32)
            # FourierStateEncoder: (B*N, T, D) -> (B*N, T, token_dim)
            tokens_reshaped = self.fourier_encoder(x_reshaped)  # (B*N, T, token_dim)
            # Reshape back: (B*N, T, token_dim) -> (B, T, N, token_dim)
            tokens = tokens_reshaped.reshape(B, N, T, self.token_dim).transpose(1, 2)  # (B, T, N, token_dim)
        elif self.encoder_type == "image":
            # Reshape for ViT: (B, T, N, *D) -> (B*T*N, C, H, W)
            if len(self.data_shape) == 2:
                # (B, T, N, H, W) -> (B*T*N, H, W) -> (B*T*N, 1, H, W)
                x_img = x.reshape(B * T * N, self.data_shape[0], self.data_shape[1]).unsqueeze(1)
                # (B*T*N, 1, H, W) -> (B*T*N, 3, H, W)
                x_img = x_img.repeat(1, 3, 1, 1)
            elif len(self.data_shape) == 3:
                if self.data_shape[0] == 3:
                    # (B, T, N, 3, H, W) -> (B*T*N, 3, H, W)
                    x_img = x.reshape(B * T * N, 3, self.data_shape[1], self.data_shape[2])
                else:
                    # (B, T, N, H, W, 3) -> (B*T*N, H, W, 3) -> (B*T*N, 3, H, W)
                    x_img = x.reshape(B * T * N, self.data_shape[0], self.data_shape[1], self.data_shape[2])
                    x_img = x_img.permute(0, 3, 1, 2)  # (B*T*N, 3, H, W)
            else:
                raise ValueError(f"Unexpected image shape: {self.data_shape}")
            if x_img.dtype != torch.float32:
                x_img = x_img.to(torch.float32)

            # ViT: (B*T*N, C, H, W) -> (B*T*N, num_patches + 1, embed_dim)
            tokens_flat = self.vit_encoder(x_img)  # (B*T*N, num_patches + 1, embed_dim=768)

            # Image tactile always uses the shared chunk encoder in FTP1HptTactileEncoder.
            # Reshape: (B*T*N, num_patches + 1, embed_dim) -> (B, T, N, num_patches + 1, embed_dim)
            tokens = tokens_flat.reshape(B, T, N, -1, self.image_encoder_config.encoder_embed_dim)
        elif self.encoder_type == "matrix":
            if hasattr(self, "shared4x4_policy_mean"):
                if x.ndim != 6 or x.shape[-3:] != (
                    *self.shared4x4_policy_mean.shape[:2],
                    self.shared4x4_policy_mean.shape[-1],
                ):
                    raise ValueError(
                        "Shared-4x4 normalization expects [B,T,N,H,W,C] with policy-stat matrix dimensions"
                    )
                if x.shape[2] != self.shared4x4_pretrain_mean.shape[0]:
                    raise ValueError(
                        f"Expected {self.shared4x4_pretrain_mean.shape[0]} tactile fingers "
                        "for shared-4x4 normalization, "
                        f"got {x.shape[2]}"
                    )
                raw = x.float() * self.shared4x4_policy_scale + self.shared4x4_policy_mean
                x = (raw - self.shared4x4_pretrain_mean[None, None, :, None, None, :]) / self.shared4x4_pretrain_scale[
                    None, None, :, None, None, :
                ]
            # Reshape for CNN: (B, T, N, *D) -> (B*T*N, *D)
            if len(self.data_shape) == 2:
                # (B, T, N, H, W) -> (B*T*N, H, W)
                x_matrix = x.reshape(B * T * N, self.data_shape[0], self.data_shape[1])
            elif len(self.data_shape) == 3:
                # (B, T, N, H, W, D) -> (B*T*N, H, W, D)
                x_matrix = x.reshape(B * T * N, self.data_shape[0], self.data_shape[1], self.data_shape[2])
            else:
                raise ValueError(f"Unexpected matrix shape: {self.data_shape}")

            if x_matrix.dtype != torch.float32:
                x_matrix = x_matrix.to(torch.float32)

            # CNN: (B*T*N, *D) -> (B*T*N, token_dim), or [B,T,N,D] for the
            # shared-4x4 encoder because dynamic per-frame coordinates and
            # their mask must stay aligned with the (B,T,N) input ordering.
            if self.tokenizer_config.matrix_encoder_type.startswith("fourier_cnn_shared4x4"):
                encoder_coordinate_mask = coordinate_mask
                if encoder_coordinate_mask is None and getattr(self.cnn_encoder, "coordinate_mask_channel", False):
                    spatial = (*self.data_shape[:2],)
                    encoder_coordinate_mask = torch.full(
                        (B, T, N, *spatial),
                        coordinate_grid is not None,
                        device=x.device,
                        dtype=torch.bool,
                    )
                tokens_flat = self.cnn_encoder(
                    x,
                    coordinates=coordinate_grid,
                    coordinate_mask=encoder_coordinate_mask,
                    num_pads=N,
                )  # (B, T, N, token_dim)
            else:
                tokens_flat = self.cnn_encoder(x_matrix)  # (B*T*N, token_dim)

            # Reshape: (B*T*N, token_dim) -> (B, T, N, token_dim)
            matrix_encoder_output_dim = self.matrix_encoder_output_dim if h_post_temporal_proj else self.token_dim
            tokens = tokens_flat.reshape(B, T, N, matrix_encoder_output_dim)  # (B, T, N, token_dim)
            if residual_tcn:
                temporal = self.temporal_in(tokens).permute(0, 2, 3, 1).reshape(B * N, -1, T)
                for layer in self.temporal_blocks:
                    dilation = layer.dilation[0]
                    update = layer(torch.nn.functional.pad(temporal, (2 * dilation, 0)))
                    temporal = temporal + torch.nn.functional.gelu(update)
                temporal = temporal.reshape(B, N, -1, T).permute(0, 3, 1, 2)
                tokens = tokens + self.temporal_scale * self.temporal_out(temporal)
            elif h_post_temporal_proj:
                tokens = self.post_temporal_proj(self.temporal(tokens))
            elif temporal_transformer:
                tokens = self.temporal(tokens)
        else:
            raise ValueError(f"Unknown encoder type: {self.encoder_type}")

        return tokens


class FTP1HptTactileEncoder(nn.Module):
    def __init__(self, config, token_dim):
        """
        Args:
            config: Model config containing tactile_input_config_file and tactile_tokenizer_config
            token_dim: Output token dimension
        """
        super().__init__()
        self.input_config_path = config.tactile_input_config_file
        self.token_dim = token_dim
        self.tokenizer_config = config.tactile_tokenizer_config
        self.base_num_tactile_tokens = 2 * self.tokenizer_config.single_hand_num_tactile_areas
        self.wrench_slots = (
            self.tokenizer_config.fingertip_wrench_slots if self.tokenizer_config.fingertip_wrench_enabled else 0
        )
        self.matrix_tactile_enabled = self.tokenizer_config.matrix_tactile_enabled
        if self.wrench_slots < 0 or self.tokenizer_config.fingertip_wrench_input_dim != 6:
            raise ValueError("fingertip wrench requires nonnegative slots and input_dim=6")
        if self.tokenizer_config.fingertip_wrench_enabled and self.wrench_slots < 1:
            raise ValueError("fingertip_wrench_enabled requires at least one fixed wrench slot")
        if not self.matrix_tactile_enabled and not self.tokenizer_config.fingertip_wrench_enabled:
            raise ValueError("At least one tactile modality (matrix or wrench) must be enabled")
        self.matrix_token_count = self.base_num_tactile_tokens if self.matrix_tactile_enabled else 0
        self.total_num_tactile_tokens = self.matrix_token_count + self.wrench_slots
        # Component identity is shared by matrix and wrench tokens. Wrench
        # tokens occupy separate output slots so they cannot overwrite matrix
        # observations, while their component ids reuse this embedding.
        self.func_area_idx_embedding = nn.Embedding(self.base_num_tactile_tokens, token_dim)
        self.matrix_modality_embedding = (
            nn.Parameter(torch.zeros(2, token_dim)) if self.tokenizer_config.matrix_modality_embeddings else None
        )
        self.wrench_modality_embedding = nn.Parameter(torch.zeros(token_dim)) if self.wrench_slots else None
        with torch.random.fork_rng(devices=[]):
            self.wrench_encoder = (
                nn.Sequential(nn.Linear(6, token_dim), nn.GELU(), nn.Linear(token_dim, token_dim))
                if self.wrench_slots > 0 and self.tokenizer_config.fingertip_wrench_encoder in {"mlp", "residual_tcn"}
                else None
            )
            self.wrench_temporal = None
            self.wrench_fourier_cnn = None
            self.wrench_mlp_tcn = None
            self.wrench_mlp_v2 = None
            if self.wrench_slots and self.tokenizer_config.fingertip_wrench_encoder == "mlp_v2":
                from openpi.models_pytorch.pad_wrench_encoder import PadWrenchMLPV2

                self.wrench_mlp_v2 = PadWrenchMLPV2(token_dim)
            elif self.wrench_slots and self.tokenizer_config.fingertip_wrench_encoder == "mlp_tcn":
                from openpi.models_pytorch.pad_wrench_encoder import PadWrenchMLPTCN

                self.wrench_mlp_tcn = PadWrenchMLPTCN(token_dim)
            if self.wrench_slots and self.tokenizer_config.fingertip_wrench_encoder == "fourier_cnn":
                from openpi.models_pytorch.pad_wrench_encoder import PadWrenchFourierCNN

                self.wrench_fourier_cnn = PadWrenchFourierCNN(
                    token_dim,
                    self.tokenizer_config.fingertip_wrench_temporal_width,
                    self.tokenizer_config.fourier_dim,
                    self.tokenizer_config.fourier_min_period,
                    self.tokenizer_config.fourier_max_period,
                )
            elif self.wrench_slots and self.tokenizer_config.fingertip_wrench_encoder == "residual_tcn":
                from openpi.models_pytorch.pad_wrench_encoder import PadWrenchTemporalResidual

                self.wrench_temporal = PadWrenchTemporalResidual(
                    token_dim, self.tokenizer_config.fingertip_wrench_temporal_width
                )

        # Load configuration first to check if there are image type data
        with open(self.input_config_path) as f:
            self.config = json.load(f)

        # Check if config contains image type data
        self.has_image_type = False
        for _domain_name, domain_config in self.config.items():
            for _tactile_key, tactile_config in domain_config.items():
                encoder_type = tactile_config.get("type", "")
                if encoder_type == "image":
                    self.has_image_type = True
                    break
            if self.has_image_type:
                break

        # Image tactile always routes through the shared chunk encoder.
        self.shared_image_chunk_encoder = None
        if self.has_image_type:
            # Use default config without modification
            shared_chunk_config = T3SharedChunkConfig()  # embed_dim=768, depth=9, num_heads=12, mlp_ratio=4
            self.shared_image_chunk_encoder = SharedImageChunkEncoder(
                embed_dim=shared_chunk_config.embed_dim,
                token_dim=token_dim,
                shared_chunk_config=shared_chunk_config,
                load_t3_pretrained_checkpoint=self.tokenizer_config.load_t3_pretrained_checkpoint,
                cache_t3_pretrained_checkpoint_dir=self.tokenizer_config.cache_t3_pretrained_checkpoint_dir,
            )

            # Freeze shared chunk encoder (t3_chunk) if frozen_shared_chunk is True
            # Note: Only freeze shared_chunk_encoder, not image_proj
            if self.tokenizer_config.frozen_shared_chunk:
                for param in self.shared_image_chunk_encoder.shared_chunk_encoder.parameters():
                    param.requires_grad = False

        # Create tokenizers with key format: f"{sensor}_{type}_{*tactile_shape}".
        # All tactile groups from the same sensor, type, and per-area shape share one tokenizer.
        self.tokenizers = nn.ModuleDict()

        # Store mapping from tactile_key to config entries for runtime sensor/function-area resolution.
        self.tactile_key_info = {}

        for _domain_name, domain_config in self.config.items():
            for tactile_key, tactile_config in domain_config.items():
                sensor = canonicalize_tactile_sensor_name(tactile_config["sensor"])
                function_areas = tactile_config["function_areas"]
                shape = tactile_config["shape"]  # [T, N, *D]
                encoder_type = canonicalize_tactile_encoder_type(tactile_config["type"])
                tactile_shape = get_tactile_encoder_shape_from_config_shape(shape)
                tokenizer_key = build_tactile_sensor_type_shape_key_from_config(sensor, encoder_type, shape)

                if tactile_key not in self.tactile_key_info:
                    self.tactile_key_info[tactile_key] = {}
                sensor_entries = self.tactile_key_info[tactile_key].setdefault(sensor, [])
                duplicate_entries = [
                    entry
                    for entry in sensor_entries
                    if tuple(entry["function_areas"]) == tuple(function_areas)
                    and tuple(entry["tactile_shape"]) == tactile_shape
                ]
                if duplicate_entries:
                    if any(entry["encoder_type"] != encoder_type for entry in duplicate_entries):
                        encoder_types = [entry["encoder_type"] for entry in duplicate_entries] + [encoder_type]
                        raise ValueError(
                            f"Ambiguous tactile config for tactile_key={tactile_key}, sensor={sensor}, "
                            f"function_areas={function_areas}, tactile_shape={tactile_shape}: "
                            f"multiple encoder types found {encoder_types}"
                        )
                else:
                    sensor_entries.append(
                        {
                            "function_areas": function_areas,
                            "tactile_shape": tactile_shape,
                            "encoder_type": encoder_type,
                            "tokenizer_key": tokenizer_key,
                        }
                    )

                if tokenizer_key not in self.tokenizers:
                    self.tokenizers[tokenizer_key] = TactileDataEncoder(
                        tokenizer_name=tokenizer_key,
                        sensor_name=sensor,
                        encoder_type=encoder_type,
                        data_shape=tactile_shape,
                        token_dim=token_dim,
                        tokenizer_config=self.tokenizer_config,
                        load_t3_pretrained_checkpoint=self.tokenizer_config.load_t3_pretrained_checkpoint,
                        cache_t3_pretrained_checkpoint_dir=self.tokenizer_config.cache_t3_pretrained_checkpoint_dir,
                    )

        if not self.matrix_tactile_enabled:
            for parameter in self.tokenizers.parameters():
                parameter.requires_grad_(False)

        # Unified projection and normalization for all tactile tokens
        # This helps learn a unified representation across different tokenizers
        # Sensor type information is implicitly encoded in the tokenizer weights
        self.unified_proj = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim),
            nn.GELU(),
            nn.Linear(token_dim, token_dim),
        )

    def forward(
        self,
        tactiles,
        tactile_function_areas,
        tactile_sensors,
        fingertip_wrench=None,
        fingertip_wrench_mask=None,
        fingertip_wrench_function_areas=None,
        tactile_coordinate_grids=None,
        tactile_spatial_mask=None,
        tactile_coordinate_mask=None,
    ):
        """
        Args:
            tactiles: dict[str, torch.Tensor] with keys like 'left_tactile_palm', 'left_tactile_fingers', etc.
                     Each tensor has shape (B, T, N, *D)
            tactile_function_areas: dict[str, torch.Tensor] with same keys as tactiles
                                   Each tensor has shape (B, N) with function area indices (same across batch)
            tactile_sensors: dict[str, list[str]] with same keys as tactiles
                            Each value is a list of sensor names (strings) of length B
        Returns:
            tokens: (B, T * total_num_tactile_tokens, token_dim) tensor
                    If T > 1, arranged as [t=0 tokens], [t=1 tokens], ...
            pad_masks: (B, T * total_num_tactile_tokens) bool tensor
                    True means valid tactile token, False means padded blank token.
        """
        tactile_keys = list(tactiles.keys()) if tactiles is not None else []
        if self.matrix_tactile_enabled and not tactile_keys:
            raise ValueError("Matrix tactile is enabled but no matrix tactile inputs were supplied")
        if not self.matrix_tactile_enabled and tactile_keys:
            raise ValueError("Matrix tactile inputs were supplied to a wrench-only tokenizer")
        if tactile_keys:
            batch_size = tactiles[tactile_keys[0]].shape[0]
            device = tactiles[tactile_keys[0]].device
            T = tactiles[tactile_keys[0]].shape[1]
        elif fingertip_wrench is not None:
            batch_size, T = fingertip_wrench.shape[:2]
            device = fingertip_wrench.device
        else:
            raise ValueError("No matrix or wrench values were supplied")

        # Assert that all tactile_function_areas have shape (B, N)
        for tactile_key in tactile_keys:
            func_areas = tactile_function_areas[tactile_key]
            assert func_areas.dim() == 2, (
                f"tactile_function_areas[{tactile_key}] must have shape (B, N), got {func_areas.shape}"
            )

        # Initialize output tokens/masks:
        # - token values for missing areas are strict zeros (non-learnable blank)
        # - pad mask for missing areas is False so downstream attention ignores them
        output_tokens = torch.zeros(batch_size, T, self.total_num_tactile_tokens, self.token_dim, device=device)
        output_pad_masks = torch.zeros(batch_size, T, self.total_num_tactile_tokens, dtype=torch.bool, device=device)

        # Process each tactile_key and fill in the corresponding function areas
        for tactile_key in tactile_keys:
            tactile_data = tactiles[tactile_key]  # (B, T, N, *D)
            func_areas = tactile_function_areas[tactile_key]  # (B, N)
            sensors = tactile_sensors[tactile_key]  # List of length B, each element is a list of strings

            B, T_data, N = tactile_data.shape[:3]
            assert T_data == T, f"Time dimension mismatch: {T_data} != {T}"

            # Since all samples in batch are from the same domain, use the first sample's sensor.
            sensor_name = sensors[0][0] if isinstance(sensors[0], list) else sensors[0]
            sensor_name = canonicalize_tactile_sensor_name(sensor_name)
            actual_areas = sorted(func_areas[0].tolist())
            actual_tactile_shape = get_tactile_encoder_shape_from_data_shape(
                tactile_data.shape,
                tactile_function_areas=func_areas,
            )

            # Get info for this (tactile_key, sensor_name) pair
            if tactile_key not in self.tactile_key_info:
                raise ValueError(f"No config found for tactile_key: {tactile_key}")
            sensor_info_map = self.tactile_key_info[tactile_key]
            if sensor_name not in sensor_info_map:
                # Fallback: some zarr datasets store the sensor name as an integer (e.g. 0)
                # instead of the proper string. Try to resolve via str() first, then match
                # by actual function_areas + tactile shape from the batch.
                sensor_name_str = canonicalize_tactile_sensor_name(sensor_name)
                if sensor_name_str in sensor_info_map:
                    sensor_name = sensor_name_str
                else:
                    matched_sensors = [
                        s
                        for s, entries in sensor_info_map.items()
                        if any(
                            sorted(entry["function_areas"]) == actual_areas
                            and tuple(entry["tactile_shape"]) == actual_tactile_shape
                            for entry in entries
                        )
                    ]
                    if len(matched_sensors) == 1:
                        logging.warning(
                            f"sensor_name={repr(sensor_name)} not found for tactile_key={tactile_key}. "
                            f"Matched by function_areas {actual_areas} and tactile_shape {actual_tactile_shape} "
                            f"→ using sensor '{matched_sensors[0]}'. "
                            f"Please check the zarr data for this dataset (sensor field may be storing "
                            f"an integer instead of a string)."
                        )
                        sensor_name = matched_sensors[0]
                    else:
                        raise ValueError(
                            f"No config found for tactile_key: {tactile_key}, sensor: {sensor_name}. "
                            f"Available sensors: {list(sensor_info_map.keys())}. "
                            f"Fallback by function_areas {actual_areas} and tactile_shape {actual_tactile_shape} "
                            f"found {len(matched_sensors)} "
                            f"candidates {matched_sensors} (ambiguous). "
                            f"Please fix the zarr sensor name field for this dataset."
                        )
            sensor_entries = sensor_info_map[sensor_name]
            matching_entries = [
                entry for entry in sensor_entries if tuple(entry["tactile_shape"]) == actual_tactile_shape
            ]
            if not matching_entries:
                raise ValueError(
                    f"No config entry found for tactile_key={tactile_key}, sensor={sensor_name}, "
                    f"tactile_shape={actual_tactile_shape}. Available entries: {sensor_entries}"
                )
            exact_area_entries = [
                entry for entry in matching_entries if sorted(entry["function_areas"]) == actual_areas
            ]
            if exact_area_entries:
                matching_entries = exact_area_entries

            tokenizer_keys = {entry["tokenizer_key"] for entry in matching_entries}
            if len(tokenizer_keys) > 1:
                raise ValueError(
                    f"Ambiguous tokenizer resolution for tactile_key={tactile_key}, sensor={sensor_name}, "
                    f"tactile_shape={actual_tactile_shape}, function_areas={actual_areas}. "
                    f"Matching entries: {matching_entries}"
                )
            tokenizer_key = next(iter(tokenizer_keys))
            if tokenizer_key not in self.tokenizers:
                raise ValueError(f"No tokenizer found for key: {tokenizer_key}")

            tokenizer = self.tokenizers[tokenizer_key]
            coordinate_grid = None if tactile_coordinate_grids is None else tactile_coordinate_grids.get(tactile_key)
            coordinate_mask = None if tactile_coordinate_mask is None else tactile_coordinate_mask.get(tactile_key)
            spatial = None if tactile_spatial_mask is None else tactile_spatial_mask.get(tactile_key)
            if spatial is not None:
                spatial = torch.as_tensor(spatial, device=device, dtype=torch.bool)
                expected = (*tactile_data.shape[:3], *actual_tactile_shape[:2])
                if tuple(spatial.shape) != expected:
                    raise ValueError(f"Spatial mask shape mismatch for {tactile_key}: {spatial.shape} != {expected}")
            if coordinate_mask is not None:
                coordinate_mask = torch.as_tensor(coordinate_mask, device=device, dtype=torch.bool)
                expected_coordinate_mask = (*tactile_data.shape[:3], *actual_tactile_shape[:2])
                if tuple(coordinate_mask.shape) != expected_coordinate_mask:
                    raise ValueError(
                        f"Coordinate mask shape mismatch for {tactile_key}: "
                        f"{coordinate_mask.shape} != {expected_coordinate_mask}"
                    )
            elif coordinate_grid is not None:
                # Coordinate inputs are valid by default; callers that need a
                # stricter per-cell mask should pass tactile_coordinate_mask.
                coordinate_mask = torch.ones(
                    (*tactile_data.shape[:3], *actual_tactile_shape[:2]),
                    device=device,
                    dtype=torch.bool,
                )
            if spatial is not None and tokenizer.tokenizer_config.matrix_encoder_type in (
                "fourier_cnn_channel_masked",
                "fourier_cnn_coord_concat_channel_masked",
            ):
                encoded_tokens = tokenizer(
                    tactile_data,
                    coordinate_grid=coordinate_grid,
                    force_channel_mask=spatial[..., None],
                    coordinate_mask=coordinate_mask,
                )
            elif tokenizer.encoder_type == "matrix" and (
                coordinate_grid is not None
                or isinstance(getattr(tokenizer, "cnn_encoder", None), MatrixCNNCoordinateConcatEncoder)
                or getattr(getattr(tokenizer, "cnn_encoder", None), "uses_coordinate_grid", False)
            ):
                encoded_tokens = tokenizer(
                    tactile_data,
                    coordinate_grid=coordinate_grid,
                    coordinate_mask=coordinate_mask,
                )
            else:
                encoded_tokens = tokenizer(tactile_data)
            if tokenizer.encoder_type == "matrix" and self.matrix_modality_embedding is not None:
                channels = actual_tactile_shape[-1] if len(actual_tactile_shape) == 3 else 1
                if channels not in (1, 3):
                    raise ValueError("Matrix modality identities currently support scalar pressure or 3D force")
                encoded_tokens = encoded_tokens + self.matrix_modality_embedding[0 if channels == 1 else 1]

            if tokenizer.encoder_type == "image":
                if self.shared_image_chunk_encoder is None:
                    raise ValueError(
                        f"shared_image_chunk_encoder is required for image tactile tokenizer {tokenizer_key}"
                    )
                # encoded_tokens shape: (B, T, N, num_patches+1, embed_dim)
                B_tokens, T_tokens, N_tokens, num_patches_plus_one, embed_dim = encoded_tokens.shape
                tokens_flat = encoded_tokens.reshape(B_tokens * T_tokens * N_tokens, num_patches_plus_one, embed_dim)
                tokens_cls = self.shared_image_chunk_encoder(tokens_flat)  # (B*T*N, token_dim)
                encoded_tokens = tokens_cls.reshape(B_tokens, T_tokens, N_tokens, self.token_dim)

            # Fill encoded tokens into output_tokens based on function_area indices
            # All tokenizers now return (B, T, N, token_dim)
            # Since func_areas are the same across batch, we can use the first sample's func_areas as indices
            # Get fill indices: func_areas[0] is (N,), expand to (T, N) for all time steps
            fill_idx = func_areas[0].unsqueeze(0).expand(T, -1)  # (N,) -> (1, N) -> (T, N)

            # Assert that all indices are valid
            assert (fill_idx >= 0).all() and (fill_idx < self.base_num_tactile_tokens).all(), (
                f"Invalid function_area indices in {tactile_key}: {fill_idx}. "
                f"Must be in [0, {self.base_num_tactile_tokens})"
            )

            # Fill tokens for each time step
            for t in range(T):
                # Fill all positions at once using advanced indexing
                # output_tokens[:, t, fill_idx[t], :] shape: (B, N, token_dim)
                # encoded_tokens[:, t, :, :] shape: (B, N, token_dim)
                output_tokens[:, t, fill_idx[t], :] = encoded_tokens[:, t, :, :]
                output_pad_masks[:, t, fill_idx[t]] = True if spatial is None else spatial[:, t].flatten(2).any(-1)

        if fingertip_wrench is not None:
            if (
                self.wrench_encoder is None
                and self.wrench_fourier_cnn is None
                and self.wrench_mlp_v2 is None
                and self.wrench_mlp_tcn is None
            ):
                raise ValueError("fingertip_wrench was provided but wrench slots are disabled")
            if (
                fingertip_wrench.ndim != 4
                or fingertip_wrench.shape[:2] != (batch_size, T)
                or fingertip_wrench.shape[-1] != 6
            ):
                raise ValueError(f"fingertip_wrench must be [B,T,F,6], got {tuple(fingertip_wrench.shape)}")
            f = fingertip_wrench.shape[2]
            if f != self.wrench_slots:
                raise ValueError(f"Expected {self.wrench_slots} wrench slots, got {f}")
            if fingertip_wrench_mask is None or fingertip_wrench_function_areas is None:
                raise ValueError("wrench requires an explicit validity mask and component ids")
            wrench_mask = fingertip_wrench_mask.to(device=device, dtype=torch.bool)
            if tuple(wrench_mask.shape) != (batch_size, T, f):
                raise ValueError(f"fingertip_wrench_mask must be {(batch_size, T, f)}, got {tuple(wrench_mask.shape)}")
            component_ids = fingertip_wrench_function_areas.to(device=device, dtype=torch.long)
            if tuple(component_ids.shape) != (batch_size, f):
                raise ValueError(
                    f"fingertip_wrench_function_areas must be {(batch_size, f)}, got {tuple(component_ids.shape)}"
                )
            if (component_ids < 0).any() or (component_ids >= self.base_num_tactile_tokens).any():
                raise ValueError("wrench component ids must index existing tactile components")
            wrench_values = fingertip_wrench.float()
            if not torch.isfinite(wrench_values[wrench_mask]).all():
                raise ValueError("Observed fingertip wrench values must be finite")
            wrench_values = torch.where(wrench_mask[..., None], wrench_values, torch.zeros_like(wrench_values))
            if self.wrench_fourier_cnn is not None:
                wrench_tokens = self.wrench_fourier_cnn(wrench_values, wrench_mask)
            elif self.wrench_mlp_v2 is not None:
                wrench_tokens = self.wrench_mlp_v2(wrench_values)
            elif self.wrench_mlp_tcn is not None:
                wrench_tokens = self.wrench_mlp_tcn(wrench_values, wrench_mask)
            else:
                wrench_tokens = self.wrench_encoder(wrench_values)
            if self.wrench_temporal is not None:
                wrench_tokens = self.wrench_temporal(wrench_tokens, wrench_mask)
            if self.tokenizer_config.tactile_component_identity_embedding:
                wrench_tokens = wrench_tokens + self.func_area_idx_embedding(component_ids)[:, None]
            if self.wrench_modality_embedding is not None:
                wrench_tokens = wrench_tokens + self.wrench_modality_embedding[None, None, None]
            output_tokens[:, :, self.matrix_token_count :, :] = wrench_tokens
            output_pad_masks[:, :, self.matrix_token_count :] = wrench_mask
        elif fingertip_wrench_mask is not None or fingertip_wrench_function_areas is not None:
            raise ValueError("Wrench metadata was provided without wrench values")

        # Add function-area index embedding only on valid tactile tokens.
        if self.matrix_token_count:
            matrix_tokens = output_tokens[:, :, : self.base_num_tactile_tokens]
            if self.tokenizer_config.tactile_component_identity_embedding:
                func_area_emb = self.func_area_idx_embedding.weight.view(
                    1, 1, self.base_num_tactile_tokens, self.token_dim
                )
                matrix_tokens = matrix_tokens + (
                    func_area_emb
                    * output_pad_masks[:, :, : self.base_num_tactile_tokens].unsqueeze(-1).to(output_tokens.dtype)
                )
            output_tokens = torch.cat((matrix_tokens, output_tokens[:, :, self.matrix_token_count :]), dim=2)

        # Reshape: (B, T, total_num_tactile_tokens, token_dim) -> (B, T * total_num_tactile_tokens, token_dim)
        # Arrange as [t=0 tokens], [t=1 tokens], ...
        output_tokens = output_tokens.reshape(batch_size, T * self.total_num_tactile_tokens, self.token_dim)
        output_pad_masks = output_pad_masks.reshape(batch_size, T * self.total_num_tactile_tokens)

        # Apply unified projection
        output_tokens = self.unified_proj(output_tokens)
        output_tokens = output_tokens * output_pad_masks.unsqueeze(-1).to(output_tokens.dtype)

        return output_tokens, output_pad_masks

    def save_tokenizers(self, checkpoint_dir):
        """
        Save all tokenizers in self.tokenizers to separate checkpoint files.
        Also saves shared_image_chunk_encoder (which encapsulates both shared_chunk and image_proj) if it exists.

        Args:
            checkpoint_dir: Directory path where tokenizer checkpoints will be saved.
                           Each tokenizer will be saved as {tokenizer_key}.safetensors
                           shared_image_chunk_encoder will be saved as shared_image_chunk_encoder.safetensors
        """
        checkpoint_dir = pathlib.Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Save all tokenizers
        for tokenizer_key, tokenizer in self.tokenizers.items():
            tokenizer_path = checkpoint_dir / f"{tokenizer_key}.safetensors"
            # Recurrent encoders (GRU) may expose flattened parameters sharing
            # storage. Save detached contiguous tensors to avoid safetensors
            # rejecting an alias for which no canonical name exists.
            state = {name: value.detach().contiguous().clone() for name, value in tokenizer.state_dict().items()}
            safetensors.torch.save_file(state, tokenizer_path)

        # Save shared_image_chunk_encoder if it exists (encapsulates both shared_chunk and image_proj)
        if self.shared_image_chunk_encoder is not None:
            shared_chunk_path = checkpoint_dir / "shared_image_chunk_encoder.safetensors"
            safetensors.torch.save_model(self.shared_image_chunk_encoder, shared_chunk_path)

    # Tokenizer checkpoint lookup also supports earlier naming layouts:
    # {sensor}_{*shape}, {sensor}_{func_area}, and {sensor}_{area_group}.
    # Current checkpoints are keyed by {sensor}_{type}_{*shape}.
    def _tokenizer_checkpoint_matches_current_shapes(self, tokenizer: nn.Module, checkpoint_path: pathlib.Path) -> bool:
        expected_state = tokenizer.state_dict()
        try:
            with safetensors.safe_open(str(checkpoint_path), framework="pt") as handle:
                checkpoint_keys = set(handle.keys())
                if checkpoint_keys != set(expected_state.keys()):
                    return False
                for key, tensor in expected_state.items():
                    if tuple(handle.get_slice(key).get_shape()) != tuple(tensor.shape):
                        return False
        except Exception:
            return False
        return True

    def _try_load_history_tokenizer_checkpoint(
        self,
        checkpoint_dir: pathlib.Path,
        tokenizer_key: str,
        tokenizer: nn.Module,
    ) -> pathlib.Path | None:
        sensor_prefix = f"{canonicalize_tactile_sensor_name(tokenizer.sensor_name)}_"
        candidate_paths = sorted(
            path
            for path in checkpoint_dir.glob(f"{sensor_prefix}*.safetensors")
            if path.name != f"{tokenizer_key}.safetensors"
        )
        for candidate_path in candidate_paths:
            if not self._tokenizer_checkpoint_matches_current_shapes(tokenizer, candidate_path):
                continue
            safetensors.torch.load_model(tokenizer, candidate_path)
            return candidate_path
        return None

    ################################################################################

    def load_tokenizers(self, checkpoint_dir, strict=True):
        """
        Load all tokenizers from separate checkpoint files.
        Also loads shared_image_chunk_encoder (which encapsulates both shared_chunk and image_proj) if needed.

        Args:
            checkpoint_dir: Directory path where tokenizer checkpoints are stored.
                           Each tokenizer should be saved as {tokenizer_key}.safetensors
                           shared_image_chunk_encoder should be saved as shared_image_chunk_encoder.safetensors
            strict: If True, raise error if tokenizer key is missing. If False, skip missing tokenizers.

        Returns:
            Tuple of (num_loaded, num_missing) where:
            - num_loaded: Number of tokenizers successfully loaded
            - num_missing: Number of tokenizers not found in checkpoint directory
        """
        checkpoint_dir = pathlib.Path(checkpoint_dir)
        if not checkpoint_dir.exists():
            if strict:
                raise FileNotFoundError(f"Tokenizer checkpoint directory not found: {checkpoint_dir}")
            return 0, len(self.tokenizers)

        loaded_count = 0
        missing_keys = []
        loaded_tokenizer_keys = []

        # Load all tokenizers
        for tokenizer_key, tokenizer in self.tokenizers.items():
            tokenizer_path = checkpoint_dir / f"{tokenizer_key}.safetensors"
            if tokenizer_path.exists():
                if (
                    getattr(tokenizer.tokenizer_config, "matrix_encoder_type", None)
                    == "fourier_cnn_temporal_transformer"
                ):
                    checkpoint_state = safetensors.torch.load_file(str(tokenizer_path), device="cpu")
                    current_state = tokenizer.state_dict()
                    incompatible = [
                        key
                        for key, value in checkpoint_state.items()
                        if key not in current_state or current_state[key].shape != value.shape
                    ]
                    if incompatible:
                        raise ValueError(
                            f"Fourier tokenizer checkpoint is incompatible with temporal Transformer "
                            f"encoder {tokenizer_key}: {incompatible}"
                        )
                    missing_cnn = [
                        key for key in current_state if key.startswith("cnn_encoder.") and key not in checkpoint_state
                    ]
                    temporal_keys = [key for key in current_state if key.startswith("temporal.")]
                    missing_temporal = [key for key in temporal_keys if key not in checkpoint_state]
                    has_temporal = any(key in checkpoint_state for key in temporal_keys)
                    if missing_cnn or (has_temporal and missing_temporal) or (strict and missing_temporal):
                        raise ValueError(
                            f"Incomplete temporal Transformer tokenizer checkpoint "
                            f"{tokenizer_key}: {missing_cnn + missing_temporal}"
                        )
                    tokenizer.load_state_dict(checkpoint_state, strict=False)
                    logging.info(
                        "Loaded %d weights into temporal Transformer tokenizer %s (%d temporal tensors initialized)",
                        len(checkpoint_state),
                        tokenizer_key,
                        len(missing_temporal),
                    )
                elif hasattr(tokenizer, "temporal_in"):
                    checkpoint_state = safetensors.torch.load_file(str(tokenizer_path), device="cpu")
                    current_state = tokenizer.state_dict()
                    incompatible = [
                        key
                        for key, value in checkpoint_state.items()
                        if key not in current_state or current_state[key].shape != value.shape
                    ]
                    if incompatible:
                        raise ValueError(
                            f"Fourier tokenizer checkpoint is incompatible with residual-TCN encoder "
                            f"{tokenizer_key}: {incompatible}"
                        )
                    missing_spatial = [
                        key for key in current_state if key.startswith("cnn_encoder.") and key not in checkpoint_state
                    ]
                    temporal_keys = [key for key in current_state if not key.startswith("cnn_encoder.")]
                    missing_temporal = [key for key in temporal_keys if key not in checkpoint_state]
                    # Accept a complete spatial-only or residual-TCN checkpoint.
                    has_temporal = any(key in checkpoint_state for key in temporal_keys)
                    if missing_spatial or (has_temporal and missing_temporal):
                        raise ValueError(
                            f"Incomplete tokenizer checkpoint {tokenizer_key}: {missing_spatial + missing_temporal}"
                        )
                    tokenizer.load_state_dict(checkpoint_state, strict=False)
                    logging.info(
                        "Loaded %d weights into residual-TCN tokenizer %s (%d temporal tensors initialized)",
                        len(checkpoint_state),
                        tokenizer_key,
                        len(missing_temporal),
                    )
                else:
                    safetensors.torch.load_model(tokenizer, tokenizer_path)
                loaded_count += 1
                loaded_tokenizer_keys.append(tokenizer_key)
            else:
                fallback_tokenizer_path = self._try_load_history_tokenizer_checkpoint(
                    checkpoint_dir,
                    tokenizer_key,
                    tokenizer,
                )
                if fallback_tokenizer_path is not None:
                    loaded_count += 1
                    loaded_tokenizer_keys.append(tokenizer_key)
                    logging.warning(
                        "Loaded compatible tokenizer checkpoint %s for %s via sensor-prefix + module-shape match",
                        fallback_tokenizer_path.name,
                        tokenizer_key,
                    )
                else:
                    missing_keys.append(tokenizer_key)
                    if strict:
                        raise FileNotFoundError(f"Tokenizer checkpoint not found: {tokenizer_path}")

        # Load shared_image_chunk_encoder if needed.
        # This encapsulates both shared_chunk_encoder and image_proj
        if self.has_image_type:
            shared_chunk_path = checkpoint_dir / "shared_image_chunk_encoder.safetensors"
            if shared_chunk_path.exists():
                if self.shared_image_chunk_encoder is not None:
                    safetensors.torch.load_model(self.shared_image_chunk_encoder, shared_chunk_path)
                    logging.info("Loaded shared_image_chunk_encoder checkpoint (includes shared_chunk and image_proj)")
                    # Re-apply frozen_shared_chunk setting after loading weights
                    # This preserves requires_grad when the checkpoint used different settings.
                    if self.tokenizer_config.frozen_shared_chunk:
                        for param in self.shared_image_chunk_encoder.shared_chunk_encoder.parameters():
                            param.requires_grad = False
                        logging.info("Re-applied frozen_shared_chunk=True: shared_chunk_encoder parameters are frozen")
                    elif not self.tokenizer_config.frozen_shared_chunk:
                        for param in self.shared_image_chunk_encoder.shared_chunk_encoder.parameters():
                            param.requires_grad = True
                        logging.info(
                            "Re-applied frozen_shared_chunk=False: shared_chunk_encoder parameters are not frozen"
                        )
                    else:
                        logging.info(
                            "Re-applied frozen_shared_chunk=None: shared_chunk_encoder parameters are not frozen"
                        )
                else:
                    logging.warning("shared_image_chunk_encoder checkpoint exists but encoder is None")
            else:
                if strict:
                    raise FileNotFoundError(f"shared_image_chunk_encoder checkpoint not found: {shared_chunk_path}")
                else:
                    logging.warning(f"shared_image_chunk_encoder checkpoint not found: {shared_chunk_path}")

        if missing_keys:
            logging.warning(f"Missing tokenizer checkpoints: {missing_keys}")

        logging.info(f"Loaded tokenizer checkpoints: {loaded_tokenizer_keys}")

        return loaded_count, len(missing_keys)
