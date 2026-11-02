"""Discover compatible prepared datasets and sample memory-mapped batches."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .data_preparation import validate_prepared_dataset


@dataclass(frozen=True)
class PreparedDataset:
    """Validated paths and metadata for one prepared dataset."""

    name: str
    directory: Path
    train_path: Path
    validation_path: Path
    metadata: dict[str, Any]

    @property
    def training_tokens(self) -> int:
        return int(self.metadata["training_tokens"])

    @property
    def validation_tokens(self) -> int:
        return int(self.metadata["validation_tokens"])


def _binary_path(metadata_path: Path, metadata: Mapping[str, Any], split: str) -> Path:
    file_info = metadata["files"][split]
    configured = metadata.get("file_paths", {}).get(split, file_info["path"])
    path = Path(configured)
    return path if path.is_absolute() else metadata_path.parent / path


def discover_prepared_datasets(
    dataset_root: str | Path,
    tokenizer_fingerprint: str,
    *,
    verify_hashes: bool = False,
) -> dict[str, PreparedDataset]:
    """Find only completed datasets with an exact tokenizer fingerprint."""

    root = Path(dataset_root)
    discovered: dict[str, PreparedDataset] = {}
    if not root.exists():
        return discovered
    for metadata_path in root.glob("*/*/metadata.json"):
        try:
            raw = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if raw.get("completion_status") != "complete":
            continue
        if raw.get("tokenizer_fingerprint") != tokenizer_fingerprint:
            continue
        metadata = validate_prepared_dataset(
            metadata_path,
            expected_tokenizer_fingerprint=tokenizer_fingerprint,
            verify_hashes=verify_hashes,
        )
        name = str(metadata["dataset_identifier"])
        if name in discovered:
            raise ValueError(
                f"Multiple compatible prepared artifacts found for {name!r}; "
                "select an unambiguous dataset root."
            )
        discovered[name] = PreparedDataset(
            name=name,
            directory=metadata_path.parent,
            train_path=_binary_path(metadata_path, metadata, "train"),
            validation_path=_binary_path(metadata_path, metadata, "validation"),
            metadata=metadata,
        )
    return discovered


def _normalize_weights(
    names: Sequence[str],
    weights: Mapping[str, float] | None,
) -> np.ndarray:
    if weights is None:
        return np.full(len(names), 1.0 / len(names), dtype=np.float64)
    missing = [name for name in names if name not in weights]
    extra = [name for name in weights if name not in names]
    if missing or extra:
        raise ValueError(f"Dataset weights differ; missing={missing}, extra={extra}")
    values = np.asarray([weights[name] for name in names], dtype=np.float64)
    if np.any(values < 0) or values.sum() <= 0:
        raise ValueError("Dataset weights must be non-negative with a positive sum.")
    return values / values.sum()


class MultiDatasetBatcher:
    """Sample shifted batches from one or more independent uint32 memmaps.

    A selected dataset supplies the whole batch.  Across calls, datasets are
    chosen according to ``dataset_weights``; no giant concatenated file is made.
    """

    def __init__(
        self,
        datasets: Mapping[str, PreparedDataset],
        *,
        block_size: int,
        batch_size: int,
        dataset_weights: Mapping[str, float] | None = None,
        device: str | torch.device = "cpu",
        seed: int = 42,
    ) -> None:
        if not datasets:
            raise ValueError("At least one prepared dataset must be selected.")
        if block_size <= 0 or batch_size <= 0:
            raise ValueError("block_size and batch_size must be positive.")
        self.datasets = dict(datasets)
        self.names = list(self.datasets)
        self.probabilities = _normalize_weights(self.names, dataset_weights)
        self.block_size = int(block_size)
        self.batch_size = int(batch_size)
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        self.seed = int(seed)
        self.last_dataset: str | None = None
        self._memmaps: dict[tuple[str, str], np.memmap] = {}

        for name, prepared in self.datasets.items():
            for split, path in (
                ("train", prepared.train_path),
                ("validation", prepared.validation_path),
            ):
                data = np.memmap(path, dtype=np.uint32, mode="r")
                if len(data) <= self.block_size:
                    raise ValueError(
                        f"{name}/{split} has {len(data)} tokens; need more than "
                        f"block_size={self.block_size}."
                    )
                self._memmaps[(name, split)] = data

    def sample_dataset_name(self) -> str:
        """Sample and return one dataset using configured probabilities."""

        index = int(self.rng.choice(len(self.names), p=self.probabilities))
        return self.names[index]

    def get_batch(
        self,
        split: str = "train",
        *,
        dataset_name: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``x, y`` with targets shifted by exactly one token."""

        normalized_split = "validation" if split in {"val", "validation"} else split
        if normalized_split not in {"train", "validation"}:
            raise ValueError("split must be 'train', 'val' or 'validation'.")
        selected = dataset_name or self.sample_dataset_name()
        if selected not in self.datasets:
            raise KeyError(f"Dataset {selected!r} is not selected.")
        data = self._memmaps[(selected, normalized_split)]
        starts = self.rng.integers(
            0,
            len(data) - self.block_size,
            size=self.batch_size,
        )
        sequences = np.stack(
            [data[start : start + self.block_size + 1] for start in starts]
        ).astype(np.int64, copy=False)
        x = torch.from_numpy(sequences[:, :-1].copy()).to(self.device)
        y = torch.from_numpy(sequences[:, 1:].copy()).to(self.device)
        self.last_dataset = selected
        return x, y

    def get_fixed_validation_batch(
        self,
        dataset_name: str,
        batch_index: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return a stable validation batch for checkpoint comparisons."""

        if dataset_name not in self.datasets:
            raise KeyError(dataset_name)
        seed_bytes = hashlib.sha256(
            f"{self.seed}:{dataset_name}:{batch_index}".encode("utf-8")
        ).digest()[:8]
        rng = np.random.default_rng(int.from_bytes(seed_bytes, "big"))
        data = self._memmaps[(dataset_name, "validation")]
        starts = rng.integers(
            0,
            len(data) - self.block_size,
            size=self.batch_size,
        )
        sequences = np.stack(
            [data[start : start + self.block_size + 1] for start in starts]
        ).astype(np.int64, copy=False)
        return (
            torch.from_numpy(sequences[:, :-1].copy()).to(self.device),
            torch.from_numpy(sequences[:, 1:].copy()).to(self.device),
        )

    def describe(self) -> list[dict[str, Any]]:
        """Return token counts and sampling probabilities for display."""

        return [
            {
                "dataset": name,
                "training_tokens": self.datasets[name].training_tokens,
                "validation_tokens": self.datasets[name].validation_tokens,
                "sampling_probability": float(self.probabilities[index]),
            }
            for index, name in enumerate(self.names)
        ]
