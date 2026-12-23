"""PyTorch data loading for CAFT/FTP-1."""

from __future__ import annotations

from collections.abc import Iterator
import logging
import math
import multiprocessing
import random
import typing
from typing import Protocol
from typing import SupportsIndex
from typing import TypeVar

import numpy as np
import torch
import torch.distributed as dist

from openpi.dataset_zarr import MultiZarrDataset
import openpi.models.model as _model
import openpi.training.config as _config
import openpi.transforms as _transforms

T_co = TypeVar("T_co", covariant=True)


class Dataset(Protocol[T_co]):
    """Random-access dataset."""

    def __getitem__(self, index: SupportsIndex) -> T_co: ...

    def __len__(self) -> int: ...


class DataLoader(Protocol[T_co]):
    """Iterable batch loader."""

    def data_config(self) -> _config.DataConfig: ...

    def __iter__(self) -> Iterator[T_co]: ...


class TransformedDataset(Dataset[T_co]):
    def __init__(self, dataset: Dataset, transforms: list[_transforms.DataTransformFn]):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)

    def __getitem__(self, index: SupportsIndex) -> T_co:
        return self._transform(self._dataset[index])

    def __len__(self) -> int:
        return len(self._dataset)


def _unwrap_dataset(dataset: Dataset[T_co]) -> Dataset[T_co]:
    """Strip transformation wrappers to recover the underlying dataset."""
    visited_ids: set[int] = set()
    while True:
        inner = getattr(dataset, "_dataset", None)
        if inner is None or inner is dataset or id(inner) in visited_ids:
            break
        visited_ids.add(id(dataset))
        dataset = inner
    return dataset


def create_torch_dataset(
    data_config: _config.DataConfig,
    action_horizon: int,
    model_config: _model.BaseModelConfig,
    sample_ratio: float = 1.0,
) -> tuple[Dataset, Dataset | None]:
    """Create train and optional validation datasets from the configured Zarr archive."""
    del model_config
    if data_config.repo_id is None:
        raise ValueError("repo_id must be set")
    if not getattr(data_config, "dataset_config_path", ""):
        raise ValueError("dataset_config_path must be set for CAFT training")

    train_dataset = MultiZarrDataset(data_config, action_horizon, split="train")
    if sample_ratio < 1.0:
        train_dataset.set_sample_ratio(sample_ratio)

    val_dataset = None
    if data_config.use_val_dataset:
        val_dataset = train_dataset.get_val_dataset()
        if val_dataset is not None and sample_ratio < 1.0:
            val_dataset.set_sample_ratio(sample_ratio)
    return train_dataset, val_dataset


def _create_torch_data_loader(
    dataset: Dataset,
    data_config: _config.DataConfig,
    batch_size: int,
    shuffle: bool,
    num_batches: int | None,
    num_workers: int,
    seed: int,
    domain_batch_split: bool,
    prefetch_factor: int = 2,
) -> DataLoader:
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    if batch_size % world_size != 0:
        raise ValueError(f"batch_size={batch_size} must be divisible by world_size={world_size}")
    local_batch_size = batch_size // world_size
    if local_batch_size <= 0:
        raise ValueError("Local batch size must be positive")

    sampler = None
    batch_sampler = None
    base_dataset = _unwrap_dataset(dataset)
    if domain_batch_split:
        if not isinstance(base_dataset, MultiZarrDataset):
            raise ValueError("domain_batch_split requires a MultiZarrDataset")
        domain_lengths = np.diff(np.asarray(base_dataset.domain_dataset_length_cumsum))
        if np.count_nonzero(domain_lengths > 0) > 1:
            batch_sampler = DomainBatchSampler(
                dataset=base_dataset,
                batch_size=local_batch_size,
                shuffle=shuffle,
                seed=seed,
                world_size=world_size,
                rank=rank,
                task_balanced=bool(getattr(data_config, "task_balanced_sampling", False)),
            )
    if batch_sampler is None and dist.is_initialized():
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=shuffle,
            drop_last=True,
        )

    loader = TorchDataLoader(
        dataset,
        local_batch_size=local_batch_size,
        shuffle=(sampler is None and batch_sampler is None and shuffle),
        sampler=sampler,
        batch_sampler=batch_sampler,
        num_batches=num_batches,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        seed=seed,
    )
    return DataLoaderImpl(data_config, loader)


def create_torch_data_loader(
    data_config: _config.DataConfig,
    model_config: _model.BaseModelConfig,
    action_horizon: int,
    batch_size: int,
    *,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    num_workers: int = 0,
    val_num_workers: int = 0,
    prefetch_factor: int = 2,
    seed: int = 0,
    load_zarr_norm_stats: bool = False,
    domain_batch_split: bool = False,
) -> tuple[DataLoader, DataLoader | None]:
    del skip_norm_stats
    train_dataset, val_dataset = create_torch_dataset(data_config, action_horizon, model_config)
    if load_zarr_norm_stats:
        train_dataset.load_norm_stats(
            independent_norm_mode=data_config.independent_norm_mode,
            norm_time_dim=data_config.norm_time_dim,
            norm_type=data_config.norm_type,
        )
        if val_dataset is not None:
            val_dataset.load_norm_stats(
                independent_norm_mode=data_config.independent_norm_mode,
                norm_time_dim=data_config.norm_time_dim,
                norm_type=data_config.norm_type,
            )

    train_dataset = TransformedDataset(train_dataset, list(data_config.model_transforms.inputs))
    train_data_loader = _create_torch_data_loader(
        train_dataset,
        data_config,
        batch_size,
        shuffle,
        num_batches,
        num_workers,
        seed,
        domain_batch_split=domain_batch_split,
        prefetch_factor=prefetch_factor,
    )

    val_data_loader = None
    if val_dataset is not None:
        val_dataset = TransformedDataset(val_dataset, list(data_config.model_transforms.inputs))
        if len(val_dataset) == 0:
            logging.warning("Validation dataset is empty; skipping validation loader")
        else:
            val_data_loader = _create_torch_data_loader(
                val_dataset,
                data_config,
                batch_size,
                False,
                num_batches,
                val_num_workers,
                seed,
                domain_batch_split=domain_batch_split,
                prefetch_factor=prefetch_factor,
            )
    return train_data_loader, val_data_loader


def _map_tree(value, fn):
    if isinstance(value, dict):
        return {key: _map_tree(item, fn) for key, item in value.items()}
    if isinstance(value, list):
        return [_map_tree(item, fn) for item in value]
    if isinstance(value, tuple):
        return tuple(_map_tree(item, fn) for item in value)
    return fn(value)


def _collate(items: list):
    if all(item is None for item in items):
        return None
    if isinstance(items[0], dict):
        return {key: _collate([item[key] for item in items]) for key in items[0]}
    try:
        arrays = [np.asarray(item) for item in items]
        if any(arr.dtype.kind in {"U", "S"} for arr in arrays if hasattr(arr, "dtype")):
            return list(items)
        return np.stack(arrays, axis=0)
    except (TypeError, ValueError):
        return list(items)


def _to_tensor_or_keep(value):
    if isinstance(value, str | bytes) or value is None:
        return value
    if isinstance(value, np.ndarray) and value.dtype.kind in {"U", "S"}:
        return value
    try:
        return torch.as_tensor(value)
    except (TypeError, ValueError):
        return value


class TorchDataLoader:
    """Infinitely iterable PyTorch loader with deterministic worker setup."""

    def __init__(
        self,
        dataset,
        local_batch_size: int,
        *,
        shuffle: bool = False,
        sampler: torch.utils.data.Sampler | None = None,
        batch_sampler: torch.utils.data.Sampler[list[int]] | None = None,
        num_batches: int | None = None,
        num_workers: int = 0,
        prefetch_factor: int = 2,
        seed: int = 0,
    ):
        if len(dataset) < local_batch_size:
            raise ValueError(f"Batch size ({local_batch_size}) exceeds dataset size ({len(dataset)})")
        self._num_batches = num_batches
        self._batch_sampler = batch_sampler
        self._epoch = 0

        generator = torch.Generator()
        generator.manual_seed(seed)
        loader_kwargs = {
            "dataset": typing.cast(torch.utils.data.Dataset, dataset),
            "num_workers": num_workers,
            "multiprocessing_context": multiprocessing.get_context("spawn") if num_workers > 0 else None,
            "persistent_workers": num_workers > 0,
            "pin_memory": torch.cuda.is_available(),
            "collate_fn": _collate,
            "generator": generator,
        }
        if num_workers > 0:
            loader_kwargs["prefetch_factor"] = prefetch_factor
        if batch_sampler is not None:
            loader_kwargs["batch_sampler"] = batch_sampler
        else:
            loader_kwargs["batch_size"] = local_batch_size
            loader_kwargs["shuffle"] = shuffle
            loader_kwargs["sampler"] = sampler
            loader_kwargs["drop_last"] = True

        self._data_loader = torch.utils.data.DataLoader(**loader_kwargs)

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch
        if self._batch_sampler is not None and hasattr(self._batch_sampler, "set_epoch"):
            self._batch_sampler.set_epoch(epoch)

    @property
    def torch_loader(self) -> torch.utils.data.DataLoader:
        return self._data_loader

    def __iter__(self):
        num_items = 0
        while True:
            if self._batch_sampler is not None and hasattr(self._batch_sampler, "set_epoch"):
                self._batch_sampler.set_epoch(self._epoch)
            for batch in self._data_loader:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                num_items += 1
                yield _map_tree(batch, _to_tensor_or_keep)
            self._epoch += 1


class DomainBatchSampler(torch.utils.data.Sampler[list[int]]):
    """Yield batches that each contain samples from one domain."""

    def __init__(
        self,
        dataset: MultiZarrDataset,
        batch_size: int,
        *,
        shuffle: bool,
        seed: int,
        world_size: int = 1,
        rank: int = 0,
        task_balanced: bool = False,
    ) -> None:
        if batch_size <= 0 or world_size <= 0 or not 0 <= rank < world_size:
            raise ValueError("Invalid batch size, world size, or rank")
        self._batch_size = batch_size
        self._shuffle = shuffle
        self._seed = seed
        self._epoch = 0
        self._world_size = world_size
        self._rank = rank
        self._task_balanced = task_balanced

        domain_cumsum = list(map(int, dataset.domain_dataset_length_cumsum.tolist()))
        self._domain_indices = [
            list(range(start, end)) for start, end in zip(domain_cumsum, domain_cumsum[1:], strict=False) if end > start
        ]
        if not self._domain_indices:
            raise ValueError("No non-empty domains found for domain_batch_split")

        per_domain_batches = [math.ceil(len(indices) / batch_size) for indices in self._domain_indices]
        if task_balanced:
            batches_per_domain = math.ceil(max(per_domain_batches) / world_size) * world_size
            self._batches_per_domain = [batches_per_domain] * len(self._domain_indices)
        else:
            self._batches_per_domain = per_domain_batches
        self._total_batches = sum(self._batches_per_domain)

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def __len__(self) -> int:
        base, extra = divmod(self._total_batches, self._world_size)
        return base + (1 if self._rank < extra else 0)

    def _generate_all_batches(self) -> list[list[int]]:
        batches = []
        for domain_idx, domain_indices in enumerate(self._domain_indices):
            order = domain_indices[:]
            if self._shuffle:
                random.Random(self._seed + self._epoch + domain_idx).shuffle(order)
            target_batches = self._batches_per_domain[domain_idx]
            if self._task_balanced:
                required = target_batches * self._batch_size
                order = (order * math.ceil(required / len(order)))[:required]
            for batch_num in range(target_batches):
                start = batch_num * self._batch_size
                batch = order[start : start + self._batch_size]
                if len(batch) < self._batch_size:
                    batch += [batch[(idx - len(batch)) % len(batch)] for idx in range(self._batch_size - len(batch))]
                batches.append(batch)
        if self._shuffle:
            random.Random(self._seed + self._epoch).shuffle(batches)
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        for batch_idx, batch in enumerate(self._generate_all_batches()):
            if batch_idx % self._world_size == self._rank:
                yield batch


class DataLoaderImpl(DataLoader):
    def __init__(self, data_config: _config.DataConfig, data_loader: TorchDataLoader):
        self._data_config = data_config
        self._data_loader = data_loader

    def data_config(self) -> _config.DataConfig:
        return self._data_config

    def __len__(self) -> int:
        if self._data_loader._batch_sampler is not None:
            return len(self._data_loader._batch_sampler)
        return len(self._data_loader.torch_loader)

    def __iter__(self):
        for batch in self._data_loader:
            if "actions" not in batch:
                raise ValueError(f"'actions' not found in batch keys: {batch.keys()}")
            yield _model.Observation.from_dict(batch), batch["actions"]
