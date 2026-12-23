"""Gemma backbone dimensions used by the PyTorch FTP-1 model."""

from __future__ import annotations

import dataclasses
from typing import Literal


@dataclasses.dataclass(frozen=True)
class Config:
    width: int
    depth: int
    mlp_dim: int
    num_heads: int
    num_kv_heads: int
    head_dim: int


Variant = Literal[
    "dummy",
    "gemma_tiny",
    "gemma_300m",
    "gemma_300m_lora",
    "gemma_2b",
    "gemma_2b_lora",
    "gemma_small",
    "gemma_tiny_adapter",
]


def get_config(variant: Variant) -> Config:
    """Return configuration for the requested Gemma variant."""
    configs = {
        "dummy": Config(width=64, depth=4, mlp_dim=128, num_heads=8, num_kv_heads=1, head_dim=16),
        "gemma_small": Config(width=512, depth=18, mlp_dim=2048, num_heads=8, num_kv_heads=1, head_dim=256),
        "gemma_tiny": Config(width=384, depth=18, mlp_dim=1024, num_heads=8, num_kv_heads=1, head_dim=256),
        "gemma_tiny_adapter": Config(width=512, depth=8, mlp_dim=1536, num_heads=8, num_kv_heads=1, head_dim=256),
        "gemma_300m": Config(width=1024, depth=18, mlp_dim=4096, num_heads=8, num_kv_heads=1, head_dim=256),
        "gemma_300m_lora": Config(width=1024, depth=18, mlp_dim=4096, num_heads=8, num_kv_heads=1, head_dim=256),
        "gemma_2b": Config(width=2048, depth=18, mlp_dim=16_384, num_heads=8, num_kv_heads=1, head_dim=256),
        "gemma_2b_lora": Config(width=2048, depth=18, mlp_dim=16_384, num_heads=8, num_kv_heads=1, head_dim=256),
    }
    if variant not in configs:
        raise ValueError(f"Unknown variant: {variant}")
    return configs[variant]
