"""Tokenizer-aware checkpoint saving, continued pretraining and exact resume."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch


class CheckpointCompatibilityError(ValueError):
    """Raised before loading weights that are not provably compatible."""


MODEL_CONFIG_KEYS = (
    "vocab_size",
    "d_model",
    "n_heads",
    "n_layers",
    "d_ff",
    "max_seq_len",
)


def _serialize_numpy_state() -> dict[str, Any]:
    name, keys, position, has_gauss, cached = np.random.get_state()
    return {
        "bit_generator": name,
        "keys": keys.tolist(),
        "position": int(position),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached),
    }


def _restore_numpy_state(state: Mapping[str, Any]) -> None:
    np.random.set_state(
        (
            str(state["bit_generator"]),
            np.asarray(state["keys"], dtype=np.uint32),
            int(state["position"]),
            int(state["has_gauss"]),
            float(state["cached_gaussian"]),
        )
    )


def capture_random_states() -> dict[str, Any]:
    """Capture practical Python, NumPy and Torch RNG state."""

    states: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": _serialize_numpy_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["torch_cuda"] = torch.cuda.get_rng_state_all()
    return states


def restore_random_states(states: Mapping[str, Any]) -> None:
    """Restore RNG state captured by :func:`capture_random_states`."""

    random.setstate(states["python"])
    _restore_numpy_state(states["numpy"])

    # ``torch.load(..., map_location="cuda")`` also moves RNG-state tensors to
    # CUDA, but both CPU and CUDA generator APIs expect CPU uint8 state tensors.
    # Normalize here so exact resume works regardless of checkpoint map location.
    def cpu_byte_tensor(value: Any) -> torch.Tensor:
        if not isinstance(value, torch.Tensor):
            value = torch.as_tensor(value)
        return value.detach().to(device="cpu", dtype=torch.uint8)

    torch.set_rng_state(cpu_byte_tensor(states["torch_cpu"]))
    if torch.cuda.is_available() and "torch_cuda" in states:
        torch.cuda.set_rng_state_all(
            [cpu_byte_tensor(state) for state in states["torch_cuda"]]
        )


def _atomic_torch_save(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(dict(payload), temporary)
    os.replace(temporary, path)


def _torch_load(path: Path, map_location: str | torch.device) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:  # Older PyTorch releases lack weights_only.
        return torch.load(path, map_location=map_location)


def validate_checkpoint(
    checkpoint: Mapping[str, Any],
    *,
    expected_tokenizer_fingerprint: str,
    expected_model_config: Mapping[str, Any],
) -> None:
    """Reject missing or incompatible tokenizer/model metadata."""

    actual_fingerprint = checkpoint.get("tokenizer_fingerprint")
    if not actual_fingerprint:
        raise CheckpointCompatibilityError(
            "Checkpoint has no tokenizer fingerprint. It is a legacy artifact and "
            "cannot be declared compatible from vocabulary size alone."
        )
    if actual_fingerprint != expected_tokenizer_fingerprint:
        raise CheckpointCompatibilityError(
            "Checkpoint tokenizer fingerprint mismatch: "
            f"expected {expected_tokenizer_fingerprint}, found {actual_fingerprint}."
        )
    actual_config = checkpoint.get("model_config") or checkpoint.get("config")
    if not isinstance(actual_config, Mapping):
        raise CheckpointCompatibilityError("Checkpoint has no model configuration.")
    mismatches = {
        key: (actual_config.get(key), expected_model_config.get(key))
        for key in MODEL_CONFIG_KEYS
        if actual_config.get(key) != expected_model_config.get(key)
    }
    if mismatches:
        details = ", ".join(
            f"{key}: checkpoint={actual}, expected={expected}"
            for key, (actual, expected) in mismatches.items()
        )
        raise CheckpointCompatibilityError(f"Model configuration mismatch ({details}).")


def save_training_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    step: int,
    history: Mapping[str, Any],
    model_config: Mapping[str, Any],
    tokenizer_fingerprint: str,
    training_datasets: Sequence[str],
    dataset_weights: Mapping[str, float],
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save complete state needed to resume an interrupted run."""

    destination = Path(path)
    checkpoint: dict[str, Any] = {
        "schema_version": 1,
        "checkpoint_kind": "training_state",
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "step": int(step),
        "history": dict(history),
        "model_config": dict(model_config),
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "training_datasets": list(training_datasets),
        "dataset_weights": dict(dataset_weights),
        "random_states": capture_random_states(),
    }
    if extra:
        checkpoint["extra"] = dict(extra)
    _atomic_torch_save(checkpoint, destination)
    return destination


def save_model_only(
    path: str | Path,
    *,
    model: torch.nn.Module,
    model_config: Mapping[str, Any],
    tokenizer_fingerprint: str,
    training_datasets: Sequence[str],
    dataset_weights: Mapping[str, float],
) -> Path:
    """Save an inference/continued-pretraining artifact without optimizer state."""

    destination = Path(path)
    _atomic_torch_save(
        {
            "schema_version": 1,
            "checkpoint_kind": "model_only",
            "model_state_dict": model.state_dict(),
            "model_config": dict(model_config),
            "tokenizer_fingerprint": tokenizer_fingerprint,
            "training_datasets": list(training_datasets),
            "dataset_weights": dict(dataset_weights),
        },
        destination,
    )
    return destination


def load_for_continued_pretraining(
    path: str | Path,
    *,
    model: torch.nn.Module,
    expected_tokenizer_fingerprint: str,
    expected_model_config: Mapping[str, Any],
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load compatible model weights but intentionally start a new optimizer/run."""

    checkpoint = _torch_load(Path(path), map_location)
    validate_checkpoint(
        checkpoint,
        expected_tokenizer_fingerprint=expected_tokenizer_fingerprint,
        expected_model_config=expected_model_config,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    return checkpoint


def resume_training(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    expected_tokenizer_fingerprint: str,
    expected_model_config: Mapping[str, Any],
    expected_training_datasets: Sequence[str] | None = None,
    expected_dataset_weights: Mapping[str, float] | None = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Restore a complete interrupted run after strict compatibility checks."""

    checkpoint = _torch_load(Path(path), map_location)
    validate_checkpoint(
        checkpoint,
        expected_tokenizer_fingerprint=expected_tokenizer_fingerprint,
        expected_model_config=expected_model_config,
    )
    if checkpoint.get("checkpoint_kind") != "training_state":
        raise CheckpointCompatibilityError(
            "Exact resume requires a training-state checkpoint, not model-only weights."
        )
    if expected_training_datasets is not None:
        if list(checkpoint.get("training_datasets", [])) != list(expected_training_datasets):
            raise CheckpointCompatibilityError("Training dataset selection changed.")
    if expected_dataset_weights is not None:
        if dict(checkpoint.get("dataset_weights", {})) != dict(expected_dataset_weights):
            raise CheckpointCompatibilityError("Dataset mixture weights changed.")

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scaler is not None and checkpoint.get("scaler_state_dict") is not None:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    if restore_rng and checkpoint.get("random_states"):
        restore_random_states(checkpoint["random_states"])
    return checkpoint


def write_checkpoint_summary(checkpoint_path: str | Path, output_path: str | Path) -> Path:
    """Write human-readable metadata without tensor contents."""

    checkpoint = _torch_load(Path(checkpoint_path), "cpu")
    summary = {
        key: value
        for key, value in checkpoint.items()
        if key
        not in {
            "model_state_dict",
            "optimizer_state_dict",
            "scaler_state_dict",
            "random_states",
        }
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return destination
