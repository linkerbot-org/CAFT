"""Opt-in per-pad history bottleneck; policy consumes means, never decoder features.

Targets are observed normalized histories, NOT future force. Matrix geometry
is either fixed pad-local xyz or time-aligned EE-frame observation coordinates.
"""

import dataclasses
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F  # noqa: N812


@dataclasses.dataclass(frozen=True)
class TactileHistoryAEConfig:
    kind: str = "ae"
    matrix_enabled: bool = True
    wrench_enabled: bool = False
    matrix_key: str = "right_tactile_gripper"
    component_ids: tuple[int, ...] = (0, 1)
    history_offsets: tuple[int, ...] = (-31, -27, -23, -19, -15, -11, -7, -3, 0)
    sample_period_s: float = 1 / 60
    grid_shape: tuple[int, int] = (9, 8)
    coordinate_path: str | None = None
    coordinate_input: str = "static"
    coordinate_encoding: str = "fourier"
    coordinate_max_frequency: float = 8.0
    component_identity_embedding: bool = True
    coordinate_scale_m: float = 0.01
    width: int = 128
    matrix_cnn_width: int = 1024
    matrix_latents: int = 4
    matrix_latent_dim: int = 64
    wrench_latents: int = 2
    wrench_latent_dim: int = 16
    # ``mlp`` uses the 6 -> 64 -> width wrench frontend.
    # ``mlp_v2`` uses a wider per-frame wrench frontend.
    wrench_encoder: str = "mlp"
    reconstruction_weight: float = 0.1
    temporal_weight: float = 0.1
    kl_weight: float = 1e-4
    kl_ramp_steps: int = 1000
    warmup_steps: int = 1000

    def __post_init__(self):
        if self.kind not in {"ae", "vae"} or not (self.matrix_enabled or self.wrench_enabled):
            raise ValueError("Select ae/vae and at least one modality")
        if self.wrench_encoder not in {"mlp", "mlp_v2", "mlp_v2_policy"}:
            raise ValueError("wrench_encoder must be mlp, mlp_v2 or mlp_v2_policy")
        if self.coordinate_input not in {"static", "observation"}:
            raise ValueError("coordinate_input must be static or observation")
        if self.coordinate_encoding not in {"raw", "fourier"}:
            raise ValueError("coordinate_encoding must be raw or fourier")
        if not self.component_ids or len(set(self.component_ids)) != len(self.component_ids):
            raise ValueError("Component IDs must be nonempty and unique")
        if min(self.component_ids) < 0:
            raise ValueError("Component IDs must be nonnegative")
        if (
            not self.history_offsets
            or self.history_offsets[-1] != 0
            or any(a >= b for a, b in zip(self.history_offsets, self.history_offsets[1:], strict=False))
        ):
            raise ValueError("History offsets must strictly increase and end at zero")
        if (
            self.width % 4
            or min(
                self.width,
                self.matrix_cnn_width,
                self.matrix_latents,
                self.matrix_latent_dim,
                self.wrench_latents,
                self.wrench_latent_dim,
            )
            < 1
        ):
            raise ValueError("Positive dimensions required; attention width must be divisible by four")
        if self.matrix_cnn_width % 2 or min(self.grid_shape) < 1:
            raise ValueError("Matrix CNN width must be even and grid dimensions positive")
        if min(self.sample_period_s, self.coordinate_scale_m, self.reconstruction_weight) <= 0:
            raise ValueError("Sampling period, coordinate scale and reconstruction weight must be positive")
        if min(self.temporal_weight, self.kl_weight, self.kl_ramp_steps, self.warmup_steps) < 0:
            raise ValueError("Loss weights and curriculum lengths must be nonnegative")
        if self.matrix_enabled and self.coordinate_input == "static" and not self.coordinate_path:
            raise ValueError("Matrix AE requires explicit metric xyz coordinates")
        if self.coordinate_input == "observation" and not self.matrix_enabled:
            raise ValueError("Observation coordinate input requires matrix modality")
        if not math.isfinite(self.coordinate_max_frequency) or self.coordinate_max_frequency < 1:
            raise ValueError("coordinate_max_frequency must be at least 1")


class QueryBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.q_norm = nn.LayerNorm(width)
        self.kv_norm = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, 4, batch_first=True, dropout=0.0)
        self.ff = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width)
        )

    def forward(self, queries, memory, valid, *, return_attention=False):
        # All-missing pads require a safe dummy key; their outputs/loss stay masked.
        safe = valid.clone()
        safe[:, 0] |= ~valid.any(-1)
        memory = torch.where(valid[..., None], memory, 0)
        normalized_queries = self.q_norm(queries)
        normalized_memory = self.kv_norm(memory)
        update = self.attn(
            normalized_queries, normalized_memory, normalized_memory, key_padding_mask=~safe, need_weights=False
        )[0]
        attention = None
        if return_attention:
            with torch.no_grad():
                attention = self.attn(
                    normalized_queries.detach(),
                    normalized_memory.detach(),
                    normalized_memory.detach(),
                    key_padding_mask=~safe,
                    need_weights=True,
                    average_attn_weights=False,
                )[1]
        result = queries + update
        result = result + self.ff(result)
        return (result, attention) if return_attention else result


class HistoryBottleneck(nn.Module):
    def __init__(self, width, slots, latent_dim, output_dim, kind):
        super().__init__()
        self.kind = kind
        self.queries = nn.Parameter(torch.randn(slots, width) * 0.02)
        self.pool = QueryBlock(width)
        self.mean = nn.Linear(width, latent_dim)
        # Share random initialization between AE and VAE under one seed.
        with torch.random.fork_rng(devices=[]):
            self.logvar = nn.Linear(width, latent_dim) if kind == "vae" else None
        self.to_policy = nn.Linear(latent_dim, output_dim)
        self.policy_slot = nn.Parameter(torch.randn(slots, output_dim) * 0.02)
        self.to_decoder = nn.Linear(latent_dim, width)
        self.decode = QueryBlock(width)

    def encode(self, memory, valid, *, diagnostics=False):
        pooled = self.pool(
            self.queries[None].expand(memory.shape[0], -1, -1), memory, valid, return_attention=diagnostics
        )
        if diagnostics:
            hidden, attention = pooled
        else:
            hidden, attention = pooled, None
        mean = self.mean(hidden)
        logvar = self.logvar(hidden).float().clamp(-10, 6) if self.logvar is not None else None
        present = valid.any(-1)
        tokens = self.to_policy(mean) + self.policy_slot
        tokens = torch.where(present[:, None, None], tokens, 0)
        return tokens, present, mean, logvar, attention

    def reconstruct(self, mean, logvar, queries):
        # Sampling affects only reconstruction; action always reads deterministic mean.
        latent = mean
        if logvar is not None and self.training:
            latent = mean + (0.5 * logvar).exp() * torch.randn_like(mean)
        memory = self.to_decoder(latent.to(self.to_decoder.weight.dtype))
        valid = torch.ones(memory.shape[:2], dtype=torch.bool, device=memory.device)
        return self.decode(queries, memory, valid)


def masked_mean(value, valid):
    valid = valid.expand_as(value)
    return torch.where(valid, value, 0).sum() / valid.sum().clamp_min(1)


def reconstruction_losses(prediction, target, valid):
    """Normalized value and adjacent sampled-difference loss (not a time derivative)."""
    target = torch.where(valid, target.detach().float(), 0)
    prediction = prediction.float()
    value = masked_mean(F.smooth_l1_loss(prediction, target, reduction="none"), valid)
    pairs = valid[:, 1:] & valid[:, :-1]
    delta = masked_mean(
        F.smooth_l1_loss(prediction[:, 1:] - prediction[:, :-1], target[:, 1:] - target[:, :-1], reduction="none"),
        pairs,
    )
    return value, delta


class TactileHistoryAutoencoder(nn.Module):
    def __init__(self, cfg, output_dim, tokenizer_config):
        super().__init__()
        self.cfg = cfg
        width = cfg.width
        pads = len(cfg.component_ids)
        self.register_buffer("offsets", torch.tensor(cfg.history_offsets, dtype=torch.long))
        self.register_buffer("component_ids", torch.tensor(cfg.component_ids, dtype=torch.long))
        self.time_map = nn.Sequential(nn.Linear(1, width), nn.GELU(), nn.Linear(width, width))
        self.pad_embedding = nn.Embedding(pads, width) if cfg.component_identity_embedding else None
        self.policy_pad = nn.Embedding(pads, output_dim) if cfg.component_identity_embedding else None
        self.policy_modality = nn.Parameter(torch.randn(2, output_dim) * 0.02)
        if cfg.matrix_enabled:
            # Reuse the force CNN and Fourier lift. Observation coordinates
            # follow the policy tokenizer's force/XYZ channel concatenation.
            xyz = np.load(cfg.coordinate_path, allow_pickle=False)
            if xyz.shape != (pads, *cfg.grid_shape, 3) or not np.isfinite(xyz).all():
                raise ValueError("Coordinate asset must be finite [F,H,W,3] in configured component order")
            if cfg.coordinate_input == "observation":
                from openpi.models_pytorch.ftp1_blocks import MatrixCNNCoordinateConcatEncoder  # noqa: PLC0415

                coordinate_asset = torch.tensor(xyz, dtype=torch.float32)
                self.matrix_frontend = MatrixCNNCoordinateConcatEncoder(
                    (*cfg.grid_shape, 3),
                    cfg.matrix_cnn_width // 2,
                    tokenizer_config.cnn_num_layers,
                    tokenizer_config.fourier_dim,
                    tokenizer_config.fourier_min_period,
                    tokenizer_config.fourier_max_period,
                    coordinate_grid=coordinate_asset,
                    coordinate_length_scale_m=cfg.coordinate_scale_m,
                    coordinate_encoding=cfg.coordinate_encoding,
                    coordinate_max_frequency=cfg.coordinate_max_frequency,
                )
            else:
                from openpi.models_pytorch.ftp1_blocks import MatrixCNNEncoder  # noqa: PLC0415

                self.matrix_frontend = MatrixCNNEncoder(
                    (*cfg.grid_shape, 3),
                    cfg.matrix_cnn_width // 2,
                    tokenizer_config.cnn_num_layers,
                    tokenizer_config.fourier_dim,
                    tokenizer_config.fourier_min_period,
                    tokenizer_config.fourier_max_period,
                )
            del self.matrix_frontend.proj
            self.spatial_projection = nn.Conv2d(cfg.matrix_cnn_width, width, 1)
            self.register_buffer("xyz_m", torch.tensor(xyz, dtype=torch.float32))
            self.xyz_map = nn.Sequential(nn.Linear(3, width), nn.GELU(), nn.Linear(width, width))
            self.matrix = HistoryBottleneck(width, cfg.matrix_latents, cfg.matrix_latent_dim, output_dim, cfg.kind)
            self.matrix_head = nn.Linear(width, 3)
        if cfg.wrench_enabled:
            # Per-frame projection followed by history cross-attention.
            # Both MLP frontends use the same temporal path.
            if cfg.wrench_encoder == "mlp":
                self.wrench_frontend = nn.Sequential(
                    nn.Linear(6, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, width)
                )
            elif cfg.wrench_encoder == "mlp_v2_policy":
                from openpi.models_pytorch.pad_wrench_encoder import PadWrenchMLPV2  # noqa: PLC0415

                self.wrench_frontend = nn.Sequential(PadWrenchMLPV2(output_dim), nn.Linear(output_dim, width))
            else:
                self.wrench_frontend = nn.Sequential(
                    nn.Linear(6, 128),
                    nn.LayerNorm(128),
                    nn.GELU(),
                    nn.Linear(128, 256),
                    nn.LayerNorm(256),
                    nn.GELU(),
                    nn.Linear(256, 256),
                    nn.LayerNorm(256),
                    nn.GELU(),
                    nn.Linear(256, width),
                )
            self.wrench = HistoryBottleneck(width, cfg.wrench_latents, cfg.wrench_latent_dim, output_dim, cfg.kind)
            self.wrench_head = nn.Linear(width, 6)

    def _metadata(self, observation):
        temporal = getattr(observation, "tactile_history_mask", None)
        offsets = getattr(observation, "tactile_history_offsets", None)
        if temporal is None or offsets is None:
            raise ValueError("History AE needs explicit tactile_history_mask and tactile_history_offsets")
        if temporal.ndim != 2 or temporal.shape[1] != len(self.cfg.history_offsets):
            raise ValueError("History mask must be [B,T] with configured history length")
        if offsets.shape != temporal.shape or not torch.equal(offsets, self.offsets[None].expand_as(offsets)):
            raise ValueError("Sampled history offsets differ from checkpoint")
        return temporal.bool()

    def _ids(self, ids, batch):
        if (
            ids is None
            or ids.shape != (batch, len(self.cfg.component_ids))
            or not torch.equal(ids, self.component_ids[None].expand(batch, -1))
        ):
            raise ValueError("Component ordering differs from checkpoint geometry")

    def forward(self, observation, *, reconstruct=False, diagnostics=False):
        cfg = self.cfg
        temporal = self._metadata(observation)
        batch, time = temporal.shape
        pads = len(cfg.component_ids)
        dtype = self.time_map[0].weight.dtype
        time_features = self.time_map((self.offsets.float() * cfg.sample_period_s)[:, None].to(dtype))
        pad_features = self.pad_embedding.weight if self.pad_embedding is not None else None
        policy_tokens, policy_masks, losses, predictions = [], [], {}, {}

        def process(name, memory, valid, queries, target, target_valid, modality):
            branch = getattr(self, name)
            tokens, present, mean, logvar, attention = branch.encode(memory, valid, diagnostics=diagnostics)
            k = tokens.shape[1]
            tokens = tokens.reshape(batch, pads, k, -1)
            if self.policy_pad is not None:
                tokens = tokens + self.policy_pad.weight[None, :, None]
            tokens = tokens + self.policy_modality[modality]
            mask = present.reshape(batch, pads, 1).expand(-1, -1, k)
            policy_tokens.append(torch.where(mask[..., None], tokens, 0).flatten(1, 2))
            policy_masks.append(mask.flatten(1, 2))
            if diagnostics:
                selected = present.nonzero(as_tuple=True)[0]
                if selected.numel() > 0:
                    attn = attention[selected].float().mean(1)
                    selected_mean = mean[selected].detach().float()
                    slots, memory_size = attn.shape[1:]
                    entropy = -(attn.clamp_min(1e-12) * attn.clamp_min(1e-12).log()).sum(-1)
                    effective_fraction = entropy.exp() / memory_size
                    for slot in range(slots):
                        losses[f"diag_{name}_slot{slot}_latent_rms"] = selected_mean[:, slot].square().mean().sqrt()
                        losses[f"diag_{name}_slot{slot}_latent_batch_std"] = (
                            selected_mean[:, slot].var(dim=0, unbiased=False).mean().sqrt()
                        )
                        losses[f"diag_{name}_slot{slot}_attention_entropy"] = (
                            (entropy[:, slot] / math.log(max(2, memory_size))).mean().detach()
                        )
                        losses[f"diag_{name}_slot{slot}_effective_memory_fraction"] = (
                            effective_fraction[:, slot].mean().detach()
                        )
                        if memory_size % len(self.cfg.history_offsets) == 0:
                            spatial_size = memory_size // len(self.cfg.history_offsets)
                            time_mass = (
                                attn[:, slot]
                                .reshape(attn.shape[0], len(self.cfg.history_offsets), spatial_size)
                                .sum(-1)
                            )
                            for frame, mass in enumerate(time_mass.unbind(-1)):
                                losses[f"diag_{name}_slot{slot}_time{frame}_mass"] = mass.mean().detach()
                            if spatial_size > 1:
                                spatial_mass = (
                                    attn[:, slot]
                                    .reshape(attn.shape[0], len(self.cfg.history_offsets), spatial_size)
                                    .sum(1)
                                )
                                spatial_mass = spatial_mass.clamp_min(1e-12)
                                spatial_entropy = -(spatial_mass * spatial_mass.log()).sum(-1)
                                losses[f"diag_{name}_slot{slot}_spatial_entropy"] = (
                                    (spatial_entropy / math.log(spatial_size)).mean().detach()
                                )
                                losses[f"diag_{name}_slot{slot}_effective_spatial_fraction"] = (
                                    (spatial_entropy.exp() / spatial_size).mean().detach()
                                )
                    if slots > 1:
                        flat_attention = attn.detach().flatten(2)
                        flat_latent = selected_mean.flatten(2)
                        attn_norm = torch.nn.functional.normalize(flat_attention, dim=-1)
                        latent_norm = torch.nn.functional.normalize(flat_latent, dim=-1)
                        for left in range(slots):
                            for right in range(left + 1, slots):
                                losses[f"diag_{name}_attention_cos_slot{left}_{right}"] = (
                                    (attn_norm[:, left] * attn_norm[:, right]).sum(-1).mean()
                                )
                                losses[f"diag_{name}_latent_cos_slot{left}_{right}"] = (
                                    (latent_norm[:, left] * latent_norm[:, right]).sum(-1).mean()
                                )
            if reconstruct:
                decoded = branch.reconstruct(mean, logvar, queries)
                prediction = (
                    getattr(self, name + "_head")(decoded).reshape(batch, pads, time, *target.shape[3:]).transpose(1, 2)
                )
                value, delta = reconstruction_losses(prediction, target, target_valid)
                kl = mean.sum() * 0
                if logvar is not None:
                    terms = 0.5 * (mean.float().square() + logvar.exp() - 1 - logvar)
                    kl = masked_mean(terms, present[:, None, None])
                losses[name + "_reconstruction"] = value
                losses[name + "_temporal"] = delta
                losses[name + "_kl"] = kl
                predictions[name] = prediction

        if cfg.matrix_enabled:
            values = (observation.tactiles or {}).get(cfg.matrix_key)
            expected = (batch, time, pads, *cfg.grid_shape, 3)
            if values is None or tuple(values.shape) != expected:
                raise ValueError(f"Matrix AE expects {cfg.matrix_key}: {expected}")
            self._ids((observation.tactile_function_areas or {}).get(cfg.matrix_key), batch)
            spatial = (getattr(observation, "tactile_spatial_mask", None) or {}).get(cfg.matrix_key)
            if spatial is None or tuple(spatial.shape) != expected[:-1]:
                raise ValueError("Matrix AE requires explicit spatial validity [B,T,F,H,W]")
            valid = spatial.bool() & temporal[:, :, None, None, None]
            if not torch.isfinite(values[valid]).all():
                raise ValueError("Observed matrix values must be finite")
            values = torch.where(valid[..., None], values, 0).float()
            x = values.reshape(-1, *cfg.grid_shape, 3).permute(0, 3, 1, 2)
            frontend = self.matrix_frontend
            fourier = frontend._fourier_encode(x, frontend.fourier_dim, frontend.min_period, frontend.max_period)  # noqa: SLF001
            lifted = torch.cat((x, fourier), 1)
            lifted = torch.where(valid.reshape(-1, 1, *cfg.grid_shape), lifted, 0)
            if cfg.coordinate_input == "observation":
                coordinate_grids = getattr(observation, "tactile_coordinate_grids", None) or {}
                coordinates = coordinate_grids.get(cfg.matrix_key)
                if coordinates is None or tuple(coordinates.shape) != expected:
                    raise ValueError(f"Dynamic matrix coordinates must match force grid: {expected}")
                if not torch.isfinite(coordinates).all():
                    raise ValueError("Dynamic matrix coordinates contain non-finite values")
                coordinates = coordinates.to(device=values.device, dtype=torch.float32)
                coordinate_features = frontend.position_features(coordinates.reshape(-1, *cfg.grid_shape, 3))
                lifted = torch.cat((lifted.float(), coordinate_features), dim=1)
                lifted = torch.where(valid.reshape(-1, 1, *cfg.grid_shape), lifted, 0)
                coordinate_query = coordinates
                features = self.spatial_projection(frontend.cnn(lifted.to(dtype)))
            else:
                coordinate_query = self.xyz_m[None, None].expand(batch, time, -1, -1, -1, -1)
                features = self.spatial_projection(frontend.cnn(lifted.to(dtype)))
            height, width = features.shape[-2:]
            if cfg.coordinate_input == "static":
                # Match the CNN's exact pooling layout for the reference coordinates.
                coord = self.xyz_m.permute(0, 3, 1, 2)
                for layer in frontend.cnn:
                    if isinstance(layer, nn.MaxPool2d):
                        coord = F.avg_pool2d(coord, layer.kernel_size, layer.stride)
                position = self.xyz_map((coord.permute(0, 2, 3, 1) / cfg.coordinate_scale_m).to(dtype))
                position = position.reshape(1, 1, pads, height * width, cfg.width)
            features = features.permute(0, 2, 3, 1).reshape(batch, time, pads, height * width, cfg.width)
            if cfg.coordinate_input == "static":
                features = features + position
            if pad_features is not None:
                features = features + time_features[None, :, None, None] + pad_features[None, None, :, None]
            else:
                features = features + time_features[None, :, None, None]
            memory = features.permute(0, 2, 1, 3, 4).reshape(batch * pads, time * height * width, cfg.width)
            # CNN receptive fields extend beyond pool cells: attend any spatial feature at a valid pad/time.
            frame_valid = valid.flatten(3).any(-1).permute(0, 2, 1)
            memory_valid = frame_valid[..., None].expand(-1, -1, -1, height * width).reshape(batch * pads, -1)
            if cfg.coordinate_input == "static":
                query = self.xyz_map((self.xyz_m / cfg.coordinate_scale_m).to(dtype)).reshape(pads, -1, cfg.width)
                query = query[None, :, None] + time_features[None, None, :, None]
                if pad_features is not None:
                    query = query + pad_features[None, :, None, None]
                query = query.expand(batch, -1, -1, -1, -1).reshape(batch * pads, -1, cfg.width)
            else:
                query = self.xyz_map((coordinate_query / cfg.coordinate_scale_m).to(dtype))
                query = query + time_features[None, :, None, None, None]
                if pad_features is not None:
                    query = query + pad_features[None, None, :, None, None]
                query = query.permute(0, 2, 1, 3, 4, 5).reshape(batch * pads, -1, cfg.width)
            process("matrix", memory, memory_valid, query, values, valid[..., None], 0)

        if cfg.wrench_enabled:
            values = getattr(observation, "fingertip_wrench", None)
            valid = getattr(observation, "fingertip_wrench_mask", None)
            if values is None:
                if valid is not None or getattr(observation, "fingertip_wrench_function_areas", None) is not None:
                    raise ValueError("Wrench metadata without values")
                values = torch.zeros(batch, time, pads, 6, device=temporal.device)
                valid = torch.zeros(batch, time, pads, dtype=torch.bool, device=temporal.device)
            else:
                if values.shape != (batch, time, pads, 6) or valid is None or valid.shape != values.shape[:-1]:
                    raise ValueError("Expected wrench [B,T,F,6] and explicit [B,T,F] mask")
                self._ids(getattr(observation, "fingertip_wrench_function_areas", None), batch)
            valid = valid.bool() & temporal[:, :, None]
            if not torch.isfinite(values[valid]).all():
                raise ValueError("Observed wrench values must be finite")
            values = torch.where(valid[..., None], values, 0).float()
            query = time_features[None, :, None]
            if pad_features is not None:
                query = query + pad_features[None, None]
            memory = self.wrench_frontend(values.to(dtype)) + query
            memory = memory.permute(0, 2, 1, 3).reshape(batch * pads, time, cfg.width)
            query = query.expand(batch, -1, pads, -1).permute(0, 2, 1, 3).reshape(batch * pads, time, cfg.width)
            process(
                "wrench", memory, valid.permute(0, 2, 1).reshape(batch * pads, time), query, values, valid[..., None], 1
            )
        return torch.cat(policy_tokens, 1), torch.cat(policy_masks, 1), losses, predictions

    def auxiliary_loss(self, losses, step):
        modalities = [k.removesuffix("_reconstruction") for k in losses if k.endswith("_reconstruction")]
        if not modalities:
            raise ValueError("History AE auxiliary loss needs at least one reconstructed modality")
        # Keep the aggregate auxiliary-loss scale comparable across single- and
        # multi-modality inputs; each component is already normalized over
        # its own valid elements by reconstruction_losses/masked_mean.
        reconstruction = sum(losses[f"{name}_reconstruction"] for name in modalities) / len(modalities)
        temporal = sum(losses[f"{name}_temporal"] for name in modalities) / len(modalities)
        kl = sum(losses[f"{name}_kl"] for name in modalities) / len(modalities)
        ramp = min(1.0, max(0, step) / max(1, self.cfg.kl_ramp_steps))
        return (
            self.cfg.reconstruction_weight * (reconstruction + self.cfg.temporal_weight * temporal)
            + self.cfg.kl_weight * ramp * kl
        )
