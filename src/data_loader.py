"""Discover compatible prepared datasets and sample memory-mapped batches."""

from __future__ import annotations

import copy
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


class ExhaustiveDatasetBatcher:
    """Consume every prepared training token exactly once per corpus pass.

    Each dataset is divided into consecutive, non-overlapping prediction
    windows. Dataset selection is randomized in proportion to the number of
    tokens remaining, while the cursor inside each dataset only moves forward.
    The small final window is retained, so no trailing tokens are discarded.

    The batcher intentionally emits one sequence at a time. Gradient
    accumulation belongs to the training loop, which can then weight a short
    final sequence by its actual token count. ``state_dict`` contains all
    cursors and the private random-generator state required for exact resume.
    """

    STATE_SCHEMA_VERSION = 1

    def __init__(
        self,
        datasets: Mapping[str, PreparedDataset],
        *,
        block_size: int,
        device: str | torch.device = "cpu",
        seed: int = 42,
    ) -> None:
        if not datasets:
            raise ValueError("At least one prepared dataset must be selected.")
        if block_size <= 0:
            raise ValueError("block_size must be positive.")

        self.datasets = dict(datasets)
        self.names = list(self.datasets)
        self.block_size = int(block_size)
        self.device = torch.device(device)
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)
        self.last_dataset: str | None = None
        self.last_token_count = 0
        self._memmaps: dict[str, np.memmap] = {}
        self._target_tokens: dict[str, int] = {}
        self._total_sequences: dict[str, int] = {}
        self._cursors = {name: 0 for name in self.names}

        for name, prepared in self.datasets.items():
            data = np.memmap(prepared.train_path, dtype=np.uint32, mode="r")
            if len(data) < 2:
                raise ValueError(f"{name}/train needs at least two tokens.")
            target_tokens = len(data) - 1
            self._memmaps[name] = data
            self._target_tokens[name] = target_tokens
            self._total_sequences[name] = (
                target_tokens + self.block_size - 1
            ) // self.block_size

    @property
    def total_target_tokens(self) -> int:
        return sum(self._target_tokens.values())

    @property
    def consumed_target_tokens(self) -> int:
        return sum(
            min(self._cursors[name] * self.block_size, self._target_tokens[name])
            for name in self.names
        )

    @property
    def remaining_target_tokens(self) -> int:
        return self.total_target_tokens - self.consumed_target_tokens

    @property
    def total_sequences(self) -> int:
        return sum(self._total_sequences.values())

    @property
    def consumed_sequences(self) -> int:
        return sum(self._cursors.values())

    @property
    def remaining_sequences(self) -> int:
        return self.total_sequences - self.consumed_sequences

    @property
    def exhausted(self) -> bool:
        return self.remaining_sequences == 0

    def _remaining_tokens_for(self, name: str) -> int:
        return max(
            0,
            self._target_tokens[name] - self._cursors[name] * self.block_size,
        )

    def sample_dataset_name(self) -> str:
        """Choose among unfinished datasets in proportion to remaining tokens."""

        remaining = np.asarray(
            [self._remaining_tokens_for(name) for name in self.names],
            dtype=np.float64,
        )
        total = float(remaining.sum())
        if total <= 0:
            raise StopIteration("Every prepared training token has been consumed.")
        index = int(self.rng.choice(len(self.names), p=remaining / total))
        return self.names[index]

    def get_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the next unique shifted sequence and advance its cursor."""

        selected = self.sample_dataset_name()
        cursor = self._cursors[selected]
        start = cursor * self.block_size
        target_count = min(
            self.block_size,
            self._target_tokens[selected] - start,
        )
        if target_count <= 0:
            raise RuntimeError(f"Invalid exhausted cursor for {selected!r}.")

        data = self._memmaps[selected]
        sequence = np.asarray(
            data[start : start + target_count + 1],
            dtype=np.int64,
        )
        self._cursors[selected] = cursor + 1
        self.last_dataset = selected
        self.last_token_count = target_count
        return (
            torch.from_numpy(sequence[:-1].copy()).unsqueeze(0).to(self.device),
            torch.from_numpy(sequence[1:].copy()).unsqueeze(0).to(self.device),
        )

    def state_dict(self) -> dict[str, Any]:
        """Return JSON/pickle-safe state needed for an exact restart."""

        return {
            "schema_version": self.STATE_SCHEMA_VERSION,
            "dataset_names": list(self.names),
            "block_size": self.block_size,
            "seed": self.seed,
            "target_tokens": dict(self._target_tokens),
            "total_sequences": dict(self._total_sequences),
            "cursors": dict(self._cursors),
            "rng_state": copy.deepcopy(self.rng.bit_generator.state),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore cursors and RNG state after strict corpus validation."""

        if int(state.get("schema_version", -1)) != self.STATE_SCHEMA_VERSION:
            raise ValueError("Unsupported exhaustive-batcher state schema.")
        if list(state.get("dataset_names", [])) != self.names:
            raise ValueError("Exhaustive-batcher dataset order changed.")
        if int(state.get("block_size", -1)) != self.block_size:
            raise ValueError("Exhaustive-batcher block size changed.")
        if dict(state.get("target_tokens", {})) != self._target_tokens:
            raise ValueError("Prepared dataset token counts changed.")
        if dict(state.get("total_sequences", {})) != self._total_sequences:
            raise ValueError("Prepared dataset sequence counts changed.")

        raw_cursors = dict(state.get("cursors", {}))
        if set(raw_cursors) != set(self.names):
            raise ValueError("Exhaustive-batcher cursor set changed.")
        cursors = {name: int(raw_cursors[name]) for name in self.names}
        for name, cursor in cursors.items():
            if not 0 <= cursor <= self._total_sequences[name]:
                raise ValueError(f"Invalid cursor for {name!r}: {cursor}.")

        self._cursors = cursors
        self.rng.bit_generator.state = copy.deepcopy(state["rng_state"])
        self.last_dataset = None
        self.last_token_count = 0

    def progress(self) -> dict[str, Any]:
        """Return overall and per-dataset token progress."""

        datasets: dict[str, dict[str, int | float]] = {}
        for name in self.names:
            consumed = min(
                self._cursors[name] * self.block_size,
                self._target_tokens[name],
            )
            total = self._target_tokens[name]
            datasets[name] = {
                "consumed_tokens": consumed,
                "total_tokens": total,
                "fraction": consumed / total,
                "consumed_sequences": self._cursors[name],
                "total_sequences": self._total_sequences[name],
            }
        total = self.total_target_tokens
        consumed = self.consumed_target_tokens
        return {
            "consumed_tokens": consumed,
            "total_tokens": total,
            "remaining_tokens": total - consumed,
            "fraction": consumed / total,
            "consumed_sequences": self.consumed_sequences,
            "total_sequences": self.total_sequences,
            "datasets": datasets,
        }
