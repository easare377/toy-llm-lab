"""Streaming, tokenizer-aware preparation of binary language-model datasets."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
from tokenizers import Tokenizer
from tqdm.auto import tqdm

from .dataset_registry import DatasetSpec, get_dataset_spec, load_huggingface_split
from .tokenizer_utils import (
    TokenizerCompatibilityError,
    load_tokenizer,
    sha256_file,
    special_token_ids,
)

UINT32_MAX = np.iinfo(np.uint32).max


@dataclass(frozen=True)
class PreparationResult:
    """Summary returned for both completed and skipped preparation runs."""

    dataset_name: str
    output_dir: Path
    status: str
    metadata: dict[str, Any]


class PreparedDataError(RuntimeError):
    """Base class for prepared-data validation failures."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_validation_assignment(
    spec: DatasetSpec,
    record: Mapping[str, Any],
    text: str,
    *,
    seed: int,
    validation_fraction: float,
) -> bool:
    """Assign a whole document to validation using a stable hash."""

    document_key = spec.document_id(record) or text
    payload = f"{seed}\0{document_key}".encode("utf-8", errors="replace")
    bucket = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") / 2**64
    return bucket < validation_fraction


class _BinaryTokenWriter:
    """Incrementally write uint32 tokens while tracking integrity metadata."""

    def __init__(self, path: Path, token_target: int):
        self.path = path
        self.token_target = int(token_target)
        self.token_count = 0
        self.document_count = 0
        self.digest = hashlib.sha256()
        self.handle = path.open("wb")

    @property
    def complete(self) -> bool:
        return self.token_count >= self.token_target

    def append_document(self, token_ids: list[int], eos_id: int) -> int:
        """Append one document, truncating only at the configured token limit."""

        if self.complete or not token_ids:
            return 0
        remaining = self.token_target - self.token_count
        if remaining <= 0:
            return 0
        if remaining == 1:
            payload_ids = [eos_id]
        else:
            payload_ids = token_ids[: remaining - 1] + [eos_id]
        if not payload_ids:
            return 0
        array = np.asarray(payload_ids, dtype=np.uint32)
        payload = array.tobytes(order="C")
        self.handle.write(payload)
        self.digest.update(payload)
        self.token_count += len(array)
        self.document_count += 1
        return len(array)

    def close(self) -> None:
        self.handle.flush()
        os.fsync(self.handle.fileno())
        self.handle.close()

    def metadata(self) -> dict[str, Any]:
        return {
            "path": self.path.name,
            "bytes": self.path.stat().st_size,
            "sha256": self.digest.hexdigest(),
            "tokens": self.token_count,
            "documents": self.document_count,
        }


def _load_source_records(
    dataset_name: str,
    spec: DatasetSpec,
    *,
    seed: int,
    revision: str | None,
) -> dict[str, Iterable[Mapping[str, Any]]]:
    records = {
        "train": load_huggingface_split(
            dataset_name,
            spec.train_split,
            streaming=True,
            revision=revision,
            shuffle_seed=seed,
        )
    }
    if spec.validation_split:
        records["validation"] = load_huggingface_split(
            dataset_name,
            spec.validation_split,
            streaming=True,
            revision=revision,
            shuffle_seed=seed + 1,
        )
    return records


def _encode_record(
    tokenizer: Tokenizer,
    spec: DatasetSpec,
    record: Mapping[str, Any],
    *,
    include_title: bool,
    minimum_document_length: int,
) -> tuple[str, list[int]]:
    text = spec.extract_text(record, include_title=include_title)
    if len(text) < minimum_document_length:
        return text, []
    return text, tokenizer.encode(text, add_special_tokens=False).ids


def validate_prepared_dataset(
    metadata_path: str | Path,
    *,
    expected_tokenizer_fingerprint: str | None = None,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Validate completion, compatibility, sizes, hashes and uint32 layout."""

    path = Path(metadata_path)
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if metadata.get("completion_status") != "complete":
        raise PreparedDataError(f"Dataset is not marked complete: {path}")
    actual_fingerprint = metadata.get("tokenizer_fingerprint")
    if (
        expected_tokenizer_fingerprint
        and actual_fingerprint != expected_tokenizer_fingerprint
    ):
        raise TokenizerCompatibilityError(
            f"Prepared data uses tokenizer {actual_fingerprint}; expected "
            f"{expected_tokenizer_fingerprint}."
        )

    file_paths = metadata.get("file_paths", {})
    for split in ("train", "validation"):
        file_info = metadata["files"][split]
        configured = file_paths.get(split, file_info["path"])
        binary_path = Path(configured)
        if not binary_path.is_absolute():
            binary_path = path.parent / binary_path
        if not binary_path.is_file():
            raise PreparedDataError(f"Missing {split} binary: {binary_path}")
        if binary_path.stat().st_size != int(file_info["bytes"]):
            raise PreparedDataError(f"Size mismatch for {binary_path}")
        if binary_path.stat().st_size % np.dtype(np.uint32).itemsize:
            raise PreparedDataError(f"Invalid uint32 file length: {binary_path}")
        if verify_hashes:
            digest = hashlib.sha256()
            with binary_path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != file_info["sha256"]:
                raise PreparedDataError(f"SHA-256 mismatch for {binary_path}")
    return metadata


def prepare_dataset(
    *,
    dataset_name: str,
    tokenizer_path: str | Path,
    tokenizer_name: str | None = None,
    output_root: str | Path = "datasets",
    train_token_target: int,
    validation_token_target: int,
    skip_existing: bool = True,
    overwrite_existing: bool = False,
    random_seed: int = 42,
    validation_fraction: float = 0.02,
    include_title: bool = False,
    minimum_document_length: int = 1,
    source_records: Mapping[str, Iterable[Mapping[str, Any]]] | None = None,
    source_revision: str | None = None,
    show_progress: bool = True,
) -> PreparationResult:
    """Prepare one dataset using a saved tokenizer and atomic output directory.

    ``source_records`` is an injectable test/offline source.  It maps ``train``
    and optionally ``validation`` to record iterables with the registered schema.
    """

    if train_token_target <= 0 or validation_token_target <= 0:
        raise ValueError("Training and validation token targets must be positive.")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")

    spec = get_dataset_spec(dataset_name)
    tokenizer, tokenizer_metadata = load_tokenizer(tokenizer_path)
    fingerprint = tokenizer_metadata["tokenizer_fingerprint"]
    resolved_name = tokenizer_name or tokenizer_metadata["tokenizer_name"]
    ids = special_token_ids(tokenizer)
    eos_id = ids["[EOS]"]
    vocab_size = tokenizer.get_vocab_size()
    if vocab_size - 1 > UINT32_MAX:
        raise ValueError("Tokenizer vocabulary cannot be represented as uint32.")

    output_dir = Path(output_root) / dataset_name / resolved_name
    metadata_path = output_dir / "metadata.json"
    if metadata_path.exists():
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        existing_fingerprint = existing.get("tokenizer_fingerprint")
        if existing_fingerprint != fingerprint and not overwrite_existing:
            raise TokenizerCompatibilityError(
                f"{output_dir} exists for tokenizer {existing_fingerprint}, not "
                f"{fingerprint}. Reuse another tokenizer name or explicitly overwrite."
            )
        if skip_existing and not overwrite_existing:
            validated = validate_prepared_dataset(
                metadata_path,
                expected_tokenizer_fingerprint=fingerprint,
                verify_hashes=True,
            )
            return PreparationResult(dataset_name, output_dir, "skipped", validated)
        if not overwrite_existing:
            raise FileExistsError(
                f"Prepared dataset already exists: {output_dir}. Set "
                "SKIP_EXISTING=True or explicitly allow overwrite."
            )
    elif output_dir.exists() and any(output_dir.iterdir()) and not overwrite_existing:
        raise PreparedDataError(
            f"Incomplete or unregistered dataset directory exists: {output_dir}"
        )

    parent = output_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging = parent / f".{resolved_name}.{uuid.uuid4().hex}.partial"
    staging.mkdir()
    train_writer = _BinaryTokenWriter(staging / "train.bin", train_token_target)
    validation_writer = _BinaryTokenWriter(
        staging / "validation.bin", validation_token_target
    )
    stats = {
        "documents_seen": 0,
        "documents_skipped": 0,
        "documents_tokenized": 0,
    }

    records = dict(source_records) if source_records is not None else _load_source_records(
        dataset_name,
        spec,
        seed=random_seed,
        revision=source_revision,
    )

    try:
        if "validation" in records:
            split_methodology = "official source train/validation splits"
            for logical_split, writer in (
                ("train", train_writer),
                ("validation", validation_writer),
            ):
                iterator = tqdm(
                    records[logical_split],
                    desc=f"{dataset_name}: {logical_split}",
                    disable=not show_progress,
                )
                for record in iterator:
                    if writer.complete:
                        break
                    stats["documents_seen"] += 1
                    _, token_ids = _encode_record(
                        tokenizer,
                        spec,
                        record,
                        include_title=include_title,
                        minimum_document_length=minimum_document_length,
                    )
                    if not token_ids:
                        stats["documents_skipped"] += 1
                        continue
                    writer.append_document(token_ids, eos_id)
                    stats["documents_tokenized"] += 1
        else:
            split_methodology = (
                "deterministic document-level SHA-256 split from source train split "
                f"({validation_fraction:.2%} validation target probability)"
            )
            iterator = tqdm(
                records["train"],
                desc=f"{dataset_name}: deterministic split",
                disable=not show_progress,
            )
            for record in iterator:
                if train_writer.complete and validation_writer.complete:
                    break
                stats["documents_seen"] += 1
                text, token_ids = _encode_record(
                    tokenizer,
                    spec,
                    record,
                    include_title=include_title,
                    minimum_document_length=minimum_document_length,
                )
                if not token_ids:
                    stats["documents_skipped"] += 1
                    continue
                is_validation = _stable_validation_assignment(
                    spec,
                    record,
                    text,
                    seed=random_seed,
                    validation_fraction=validation_fraction,
                )
                writer = validation_writer if is_validation else train_writer
                if writer.complete:
                    continue
                writer.append_document(token_ids, eos_id)
                stats["documents_tokenized"] += 1

        train_writer.close()
        validation_writer.close()
        if not train_writer.complete or not validation_writer.complete:
            raise PreparedDataError(
                f"{dataset_name} source stream ended before its token targets "
                "were reached. Lower the targets to values no greater than the "
                "observed counts (with a little safety margin). The previous "
                "completed output, if any, was left unchanged. Observed: "
                f"train={train_writer.token_count}/{train_token_target}, "
                f"validation={validation_writer.token_count}/{validation_token_target}."
            )

        metadata: dict[str, Any] = {
            "schema_version": 1,
            "completion_status": "complete",
            "dataset_identifier": dataset_name,
            "source_dataset": spec.path,
            "source_config": spec.config,
            "source_revision": source_revision or spec.revision or "main (not pinned)",
            "source_text_field": spec.text_field,
            "source_title_field": spec.title_field if include_title else None,
            "tokenizer_name": resolved_name,
            "tokenizer_fingerprint": fingerprint,
            "vocabulary_size": vocab_size,
            "eos_id": eos_id,
            "pad_id": ids["[PAD]"],
            "binary_dtype": "uint32",
            "training_tokens": train_writer.token_count,
            "validation_tokens": validation_writer.token_count,
            "documents_processed": stats["documents_tokenized"],
            "documents_seen": stats["documents_seen"],
            "documents_skipped": stats["documents_skipped"],
            "random_seed": random_seed,
            "split_methodology": split_methodology,
            "preparation_limits": {
                "training_token_target": train_token_target,
                "validation_token_target": validation_token_target,
                "minimum_document_length": minimum_document_length,
            },
            "files": {
                "train": train_writer.metadata(),
                "validation": validation_writer.metadata(),
            },
            "created_at": _utc_now(),
        }
        (staging / "metadata.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True),
            encoding="utf-8",
        )

        backup: Path | None = None
        if output_dir.exists():
            backup = parent / f".{resolved_name}.{uuid.uuid4().hex}.backup"
            output_dir.replace(backup)
        staging.replace(output_dir)
        if backup is not None:
            shutil.rmtree(backup)
        validated = validate_prepared_dataset(
            output_dir / "metadata.json",
            expected_tokenizer_fingerprint=fingerprint,
            verify_hashes=True,
        )
        return PreparationResult(dataset_name, output_dir, "prepared", validated)
    except Exception:
        if not train_writer.handle.closed:
            train_writer.handle.close()
        if not validation_writer.handle.closed:
            validation_writer.handle.close()
        shutil.rmtree(staging, ignore_errors=True)
        raise


def inspect_legacy_binary(
    path: str | Path,
    *,
    vocab_size: int,
    chunk_tokens: int = 1_000_000,
) -> dict[str, Any]:
    """Check uint32 layout and token range without loading the file into RAM."""

    binary_path = Path(path)
    if not binary_path.is_file():
        raise FileNotFoundError(binary_path)
    if binary_path.stat().st_size % np.dtype(np.uint32).itemsize:
        raise PreparedDataError(f"Not a valid uint32 binary: {binary_path}")
    data = np.memmap(binary_path, dtype=np.uint32, mode="r")
    minimum: int | None = None
    maximum: int | None = None
    for start in range(0, len(data), chunk_tokens):
        chunk = data[start : start + chunk_tokens]
        if not len(chunk):
            continue
        chunk_min = int(chunk.min())
        chunk_max = int(chunk.max())
        minimum = chunk_min if minimum is None else min(minimum, chunk_min)
        maximum = chunk_max if maximum is None else max(maximum, chunk_max)
    if maximum is not None and maximum >= vocab_size:
        raise PreparedDataError(
            f"Token ID {maximum} in {binary_path} exceeds vocabulary {vocab_size}."
        )
    return {
        "path": str(binary_path),
        "dtype": "uint32",
        "tokens": len(data),
        "minimum_token_id": minimum,
        "maximum_token_id": maximum,
        "bytes": binary_path.stat().st_size,
    }


def assess_legacy_tinystories(
    legacy_dir: str | Path,
    tokenizer_path: str | Path,
) -> dict[str, Any]:
    """Inspect legacy binaries without claiming tokenizer compatibility.

    Range checks can reject an impossible pairing, but cannot prove that token
    IDs have the same semantic mapping.  The returned compatibility status is
    therefore deliberately ``unverified``.
    """

    tokenizer, metadata = load_tokenizer(tokenizer_path)
    result = {
        "compatibility_status": "unverified",
        "warning": (
            "Valid dtype and token ranges do not prove tokenizer identity. "
            "Do not train from these binaries until their originating tokenizer "
            "fingerprint is established explicitly."
        ),
        "candidate_tokenizer_fingerprint": metadata["tokenizer_fingerprint"],
        "train": inspect_legacy_binary(
            Path(legacy_dir) / "train.bin",
            vocab_size=tokenizer.get_vocab_size(),
        ),
        "validation": inspect_legacy_binary(
            Path(legacy_dir) / "validation.bin",
            vocab_size=tokenizer.get_vocab_size(),
        ),
    }
    return result


def register_legacy_dataset(
    *,
    legacy_dir: str | Path,
    dataset_name: str,
    tokenizer_path: str | Path,
    output_root: str | Path = "datasets",
    registered_name: str = "legacy_toy_llm",
    confirmed_tokenizer_fingerprint: str,
    confirmation: str,
    random_seed: int = 42,
) -> PreparationResult:
    """Register existing binaries without copying them.

    Token ranges cannot prove token-ID semantics.  Registration therefore
    requires the caller to supply the exact fingerprint they independently
    established and an explicit confirmation phrase.  The absolute legacy
    file paths are recorded and validated on every discovery.
    """

    required_phrase = "I CONFIRM LEGACY TOKENIZER COMPATIBILITY"
    if confirmation != required_phrase:
        raise PermissionError(
            f"Legacy registration requires confirmation={required_phrase!r}."
        )
    tokenizer, tokenizer_metadata = load_tokenizer(tokenizer_path)
    actual_fingerprint = tokenizer_metadata["tokenizer_fingerprint"]
    if confirmed_tokenizer_fingerprint != actual_fingerprint:
        raise TokenizerCompatibilityError(
            "Confirmed legacy fingerprint does not match the selected tokenizer: "
            f"{confirmed_tokenizer_fingerprint} != {actual_fingerprint}."
        )

    legacy = Path(legacy_dir).resolve()
    train_path = legacy / "train.bin"
    validation_path = legacy / "validation.bin"
    train_info = inspect_legacy_binary(train_path, vocab_size=tokenizer.get_vocab_size())
    validation_info = inspect_legacy_binary(
        validation_path, vocab_size=tokenizer.get_vocab_size()
    )
    destination = Path(output_root) / dataset_name / registered_name
    metadata_path = destination / "metadata.json"
    if destination.exists():
        raise FileExistsError(f"Legacy registration already exists: {destination}")
    destination.mkdir(parents=True)
    ids = special_token_ids(tokenizer)
    metadata = {
        "schema_version": 1,
        "completion_status": "complete",
        "dataset_identifier": dataset_name,
        "source_dataset": "legacy local toy_llm_data",
        "source_config": None,
        "source_revision": "unknown",
        "tokenizer_name": tokenizer_metadata["tokenizer_name"],
        "registration_name": registered_name,
        "tokenizer_fingerprint": actual_fingerprint,
        "vocabulary_size": tokenizer.get_vocab_size(),
        "eos_id": ids["[EOS]"],
        "pad_id": ids["[PAD]"],
        "binary_dtype": "uint32",
        "training_tokens": train_info["tokens"],
        "validation_tokens": validation_info["tokens"],
        "documents_processed": None,
        "documents_seen": None,
        "documents_skipped": None,
        "random_seed": random_seed,
        "split_methodology": "legacy source files; methodology unknown",
        "preparation_limits": {},
        "external_files": True,
        "file_paths": {
            "train": str(train_path),
            "validation": str(validation_path),
        },
        "files": {
            "train": {
                "path": train_path.name,
                "bytes": train_info["bytes"],
                "sha256": sha256_file(train_path),
                "tokens": train_info["tokens"],
                "documents": None,
            },
            "validation": {
                "path": validation_path.name,
                "bytes": validation_info["bytes"],
                "sha256": sha256_file(validation_path),
                "tokens": validation_info["tokens"],
                "documents": None,
            },
        },
        "legacy_compatibility_confirmation": confirmation,
        "created_at": _utc_now(),
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    validated = validate_prepared_dataset(
        metadata_path,
        expected_tokenizer_fingerprint=actual_fingerprint,
        verify_hashes=True,
    )
    return PreparationResult(dataset_name, destination, "registered", validated)
