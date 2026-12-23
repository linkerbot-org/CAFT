"""Minimal read-only Zarr adapter for UniVTAC episodes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import zarr


class ReplayBuffer:
    def __init__(self, root: zarr.Group) -> None:
        self.root = root
        self.data = root["data"]
        self.meta = root["meta"]

    @property
    def episode_ends(self) -> Any:
        return self.meta["episode_ends"]

    @classmethod
    def create_from_path(cls, zarr_path: str | Path, mode: str = "r") -> ReplayBuffer:
        return cls(zarr.open_group(str(Path(zarr_path).expanduser()), mode=mode))
