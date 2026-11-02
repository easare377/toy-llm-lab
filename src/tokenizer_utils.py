"""Train, save, load and fingerprint versioned byte-level BPE tokenizers."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Iterable, Iterator, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .dataset_registry import iter_dataset_texts

SPECIAL_TOKENS = ("[PAD]", "[UNK]", "[BOS]", "[EOS]")


class TokenizerCompatibilityError(ValueError):
    """Raised when an artifact was built with a different tokenizer."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Hash a file without reading it all into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tokenizer_fingerprint(tokenizer_or_path: Tokenizer | str | Path) -> str:
    """Return a stable SHA-256 identifier for exact tokenizer serialization."""

    if isinstance(tokenizer_or_path, Tokenizer):
        payload = tokenizer_or_path.to_str(pretty=False).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()
    return sha256_file(tokenizer_or_path)


def special_token_ids(tokenizer: Tokenizer) -> dict[str, int]:
    """Return all required special-token IDs or fail clearly."""

    result: dict[str, int] = {}
    missing: list[str] = []
    for token in SPECIAL_TOKENS:
        token_id = tokenizer.token_to_id(token)
        if token_id is None:
            missing.append(token)
        else:
            result[token] = int(token_id)
    if missing:
        raise ValueError(f"Tokenizer is missing required tokens: {missing}")
    return result


def read_tokenizer_metadata(tokenizer_path: str | Path) -> dict[str, Any]:
    """Read metadata stored beside ``tokenizer.json``."""

    path = Path(tokenizer_path)
    metadata_path = path.parent / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Tokenizer metadata is missing: {metadata_path}. Legacy tokenizers "
            "can still be loaded, but their identity must be registered explicitly."
        )
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def load_tokenizer(
    tokenizer_path: str | Path,
    *,
    expected_fingerprint: str | None = None,
) -> tuple[Tokenizer, dict[str, Any]]:
    """Load a tokenizer and validate its exact fingerprint.

    Legacy tokenizer files without metadata are supported: metadata is derived
    in memory and marked ``legacy_unregistered``.  This does not retroactively
    declare any existing dataset or checkpoint compatible.
    """

    path = Path(tokenizer_path)
    if not path.is_file():
        raise FileNotFoundError(f"Tokenizer file not found: {path}")
    tokenizer = Tokenizer.from_file(str(path))
    fingerprint = tokenizer_fingerprint(path)
    if expected_fingerprint and fingerprint != expected_fingerprint:
        raise TokenizerCompatibilityError(
            "Tokenizer fingerprint mismatch: "
            f"expected {expected_fingerprint}, found {fingerprint}."
        )

    metadata_path = path.parent / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        recorded = metadata.get("tokenizer_fingerprint")
        if recorded != fingerprint:
            raise TokenizerCompatibilityError(
                f"Tokenizer metadata at {metadata_path} records {recorded}, "
                f"but tokenizer.json hashes to {fingerprint}."
            )
    else:
        metadata = {
            "tokenizer_name": path.parent.name,
            "vocabulary_size": tokenizer.get_vocab_size(),
            "special_token_ids": special_token_ids(tokenizer),
            "tokenizer_fingerprint": fingerprint,
            "legacy_unregistered": True,
            "metadata_status": "derived_from_tokenizer_file",
        }
    return tokenizer, metadata


def _normalize_weights(
    names: list[str],
    weights: Mapping[str, float] | None,
) -> dict[str, float]:
    if not names:
        raise ValueError("At least one tokenizer-training dataset is required.")
    if weights is None:
        return {name: 1.0 / len(names) for name in names}
    missing = [name for name in names if name not in weights]
    extra = [name for name in weights if name not in names]
    if missing or extra:
        raise ValueError(f"Dataset-weight keys differ; missing={missing}, extra={extra}")
    if any(float(weights[name]) < 0 for name in names):
        raise ValueError("Dataset weights must be non-negative.")
    total = sum(float(weights[name]) for name in names)
    if total <= 0:
        raise ValueError("At least one dataset weight must be positive.")
    return {name: float(weights[name]) / total for name in names}


def _document_quotas(
    weights: Mapping[str, float],
    total_documents: int,
) -> dict[str, int]:
    """Allocate exact document quotas with the largest-remainder method."""

    raw = {name: total_documents * weight for name, weight in weights.items()}
    quotas = {name: math.floor(value) for name, value in raw.items()}
    remainder = total_documents - sum(quotas.values())
    order = sorted(raw, key=lambda name: (raw[name] - quotas[name], name), reverse=True)
    for name in order[:remainder]:
        quotas[name] += 1
    return quotas


def weighted_text_iterator(
    sources: Mapping[str, Iterable[str]],
    *,
    weights: Mapping[str, float] | None,
    max_documents: int,
    min_document_length: int,
    seed: int,
) -> tuple[Iterator[str], dict[str, Any]]:
    """Create a reproducible document-proportion mixture.

    Weights represent *accepted document proportions*, not byte or token
    proportions.  Exact quotas are attempted; an exhausted source can make the
    realized total smaller.  Text remains streaming and is never accumulated.
    """

    if max_documents <= 0:
        raise ValueError("max_documents must be positive.")
    names = list(sources)
    normalized = _normalize_weights(names, weights)
    quotas = _document_quotas(normalized, max_documents)
    stats: dict[str, Any] = {
        "weight_semantics": "accepted_document_proportions",
        "requested_weights": normalized,
        "document_quotas": quotas,
        "accepted_documents": {name: 0 for name in names},
        "filtered_documents": {name: 0 for name in names},
        "exhausted_sources": [],
    }

    def generate() -> Iterator[str]:
        rng = random.Random(seed)
        iterators = {name: iter(sources[name]) for name in names}
        remaining = quotas.copy()
        active = {name for name in names if remaining[name] > 0}
        while active:
            ordered = sorted(active)
            name = rng.choices(
                ordered,
                weights=[remaining[item] for item in ordered],
                k=1,
            )[0]
            try:
                candidate = next(iterators[name])
            except StopIteration:
                active.remove(name)
                stats["exhausted_sources"].append(name)
                continue
            text = candidate if isinstance(candidate, str) else str(candidate or "")
            text = text.strip()
            if len(text) < min_document_length:
                stats["filtered_documents"][name] += 1
                continue
            remaining[name] -= 1
            stats["accepted_documents"][name] += 1
            if remaining[name] <= 0:
                active.remove(name)
            yield text

    return generate(), stats


def train_tokenizer(
    *,
    tokenizer_name: str,
    dataset_names: list[str],
    output_dir: str | Path,
    vocab_size: int,
    dataset_weights: Mapping[str, float] | None = None,
    max_training_documents: int = 100_000,
    min_document_length: int = 100,
    min_frequency: int = 2,
    seed: int = 42,
    source_iterables: Mapping[str, Iterable[str]] | None = None,
    overwrite: bool = False,
) -> tuple[Tokenizer, dict[str, Any]]:
    """Train and atomically save a versioned byte-level BPE tokenizer."""

    output = Path(output_dir)
    tokenizer_path = output / "tokenizer.json"
    metadata_path = output / "metadata.json"
    if (tokenizer_path.exists() or metadata_path.exists()) and not overwrite:
        raise FileExistsError(
            f"Tokenizer output already exists at {output}. Choose another name "
            "or explicitly set overwrite=True."
        )
    if vocab_size < len(SPECIAL_TOKENS):
        raise ValueError("vocab_size is smaller than the required special-token set.")

    if source_iterables is None:
        sources = {
            name: iter_dataset_texts(name, shuffle_seed=seed + index)
            for index, name in enumerate(dataset_names)
        }
    else:
        missing = [name for name in dataset_names if name not in source_iterables]
        if missing:
            raise KeyError(f"No source iterable supplied for: {missing}")
        sources = {name: source_iterables[name] for name in dataset_names}

    documents, sampling_stats = weighted_text_iterator(
        sources,
        weights=dataset_weights,
        max_documents=max_training_documents,
        min_document_length=min_document_length,
        seed=seed,
    )

    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tokenizer.train_from_iterator(
        documents,
        trainer=trainer,
        length=max_training_documents,
    )
    special_ids = special_token_ids(tokenizer)

    output.mkdir(parents=True, exist_ok=True)
    temp_tokenizer = output / "tokenizer.json.partial"
    tokenizer.save(str(temp_tokenizer))
    fingerprint = tokenizer_fingerprint(temp_tokenizer)
    metadata = {
        "schema_version": 1,
        "tokenizer_name": tokenizer_name,
        "vocabulary_size": tokenizer.get_vocab_size(),
        "requested_vocabulary_size": vocab_size,
        "special_token_ids": special_ids,
        "training_datasets": dataset_names,
        "dataset_sampling": sampling_stats,
        "max_training_documents": max_training_documents,
        "minimum_document_length": min_document_length,
        "minimum_frequency": min_frequency,
        "training_seed": seed,
        "created_at": _utc_now(),
        "tokenizer_fingerprint": fingerprint,
    }
    temp_metadata = output / "metadata.json.partial"
    temp_metadata.write_text(
        json.dumps(metadata, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temp_tokenizer.replace(tokenizer_path)
    temp_metadata.replace(metadata_path)
    return tokenizer, metadata


def inspect_tokenizer(tokenizer: Tokenizer) -> dict[str, Any]:
    """Return notebook-friendly vocabulary and special-token information."""

    vocab = tokenizer.get_vocab()
    return {
        "vocabulary_size": tokenizer.get_vocab_size(),
        "special_token_ids": special_token_ids(tokenizer),
        "first_tokens_by_id": [
            token
            for token, _ in sorted(vocab.items(), key=lambda item: item[1])[:50]
        ],
    }
