"""Small modules for the ForeTac tactile path.

These modules live outside the three-expert FTP1 backbone. FTP1 performs mixed
attention inside its experts; this module implements multimodal fusion and
future tactile forecasting.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch import nn


class ForeTacBidirectionalFusion(nn.Module):
    """One residual bidirectional cross-attention refinement."""

    def __init__(self, vlm_dim: int, tactile_dim: int, num_heads: int = 8):
        super().__init__()
        if tactile_dim % num_heads or vlm_dim % num_heads:
            raise ValueError("vlm_dim and tactile_dim must be divisible by num_heads")
        self.tactile_from_vlm = nn.MultiheadAttention(
            tactile_dim, num_heads, kdim=vlm_dim, vdim=vlm_dim, batch_first=True
        )
        self.vlm_from_tactile = nn.MultiheadAttention(
            vlm_dim, num_heads, kdim=tactile_dim, vdim=tactile_dim, batch_first=True
        )
        self.tactile_norm = nn.LayerNorm(tactile_dim)
        self.vlm_norm = nn.LayerNorm(vlm_dim)
        # Zero-initialized residual scales leave the input behavior unchanged.
        self.tactile_scale = nn.Parameter(torch.zeros(()))
        self.vlm_scale = nn.Parameter(torch.zeros(()))

    @staticmethod
    def _key_padding(valid: Tensor) -> Tensor:
        mask = ~valid.bool()
        fully_masked = mask.all(dim=1)
        if fully_masked.any():
            mask = mask.clone()
            mask[fully_masked, 0] = False
        return mask

    def forward(
        self,
        vlm_tokens: Tensor,
        tactile_tokens: Tensor,
        vlm_valid: Tensor | None = None,
        tactile_valid: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        vlm_dtype = next(self.vlm_from_tactile.parameters()).dtype
        tactile_dtype = next(self.tactile_from_vlm.parameters()).dtype
        vlm_mask = self._key_padding(vlm_valid) if vlm_valid is not None else None
        tactile_mask = self._key_padding(tactile_valid) if tactile_valid is not None else None
        tactile_delta, _ = self.tactile_from_vlm(
            tactile_tokens.to(tactile_dtype),
            vlm_tokens.to(tactile_dtype),
            vlm_tokens.to(tactile_dtype),
            key_padding_mask=vlm_mask,
            need_weights=False,
        )
        tactile_update = self.tactile_norm(tactile_delta.to(self.tactile_norm.weight.dtype)).to(tactile_tokens.dtype)
        refined_tactile = tactile_tokens + self.tactile_scale.to(tactile_tokens.dtype) * tactile_update
        vlm_delta, _ = self.vlm_from_tactile(
            vlm_tokens.to(vlm_dtype),
            tactile_tokens.to(vlm_dtype),
            tactile_tokens.to(vlm_dtype),
            key_padding_mask=tactile_mask,
            need_weights=False,
        )
        vlm_update = self.vlm_norm(vlm_delta.to(self.vlm_norm.weight.dtype)).to(vlm_tokens.dtype)
        refined_vlm = vlm_tokens + self.vlm_scale.to(vlm_tokens.dtype) * vlm_update
        if vlm_valid is not None:
            refined_tactile = torch.where(vlm_valid.any(1)[:, None, None], refined_tactile, tactile_tokens)
        if tactile_valid is not None:
            refined_vlm = torch.where(tactile_valid.any(1)[:, None, None], refined_vlm, vlm_tokens)
        return refined_vlm, refined_tactile


class ForeTacDeltaForecaster(nn.Module):
    """Forecast normalized tactile deltas from refined tactile/VLM memory."""

    def __init__(self, tactile_dim: int, vlm_dim: int, output_dim: int, horizon: int, hidden_dim: int = 512):
        super().__init__()
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        self.horizon = horizon
        self.query = nn.Parameter(torch.randn(1, horizon, hidden_dim) * 0.02)
        self.tactile_proj = nn.Linear(tactile_dim, hidden_dim)
        self.vlm_proj = nn.Linear(vlm_dim, hidden_dim)
        layer = nn.TransformerDecoderLayer(hidden_dim, 8, 4 * hidden_dim, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, num_layers=2)
        self.output = nn.Linear(hidden_dim, output_dim)

    def forward(
        self,
        tactile_tokens: Tensor,
        vlm_tokens: Tensor,
        tactile_valid: Tensor | None = None,
        vlm_valid: Tensor | None = None,
        *,
        return_latent: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        tactile = self.tactile_proj(tactile_tokens.to(self.tactile_proj.weight.dtype))
        vlm = self.vlm_proj(vlm_tokens.to(self.vlm_proj.weight.dtype))
        memory = torch.cat([tactile, vlm], dim=1)
        if tactile_valid is None:
            tactile_valid = torch.ones(tactile.shape[:2], dtype=torch.bool, device=memory.device)
        if vlm_valid is None:
            vlm_valid = torch.ones(vlm.shape[:2], dtype=torch.bool, device=memory.device)
        memory_valid = torch.cat([tactile_valid.bool(), vlm_valid.bool()], dim=1)
        mask = ~memory_valid
        fully_masked = mask.all(dim=1)
        if fully_masked.any():
            mask = mask.clone()
            mask[fully_masked, 0] = False
        query = self.query.expand(memory.shape[0], -1, -1).to(memory.dtype)
        forecast = self.decoder(query, memory, memory_key_padding_mask=mask)
        output = self.output(forecast).to(dtype=tactile_tokens.dtype)
        return (output, forecast) if return_latent else output
