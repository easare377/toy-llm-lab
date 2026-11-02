"""Reusable building blocks for the toy GPT notebooks.

The notebooks intentionally contain configuration and experiment orchestration.
Shared implementation lives here so tokenizer training, data preparation and
model training can evolve independently.
"""

from .dataset_registry import DATASET_REGISTRY, DatasetSpec, get_dataset_spec
from .tokenizer_utils import (
    SPECIAL_TOKENS,
    load_tokenizer,
    read_tokenizer_metadata,
    tokenizer_fingerprint,
    train_tokenizer,
)

__all__ = [
    "DATASET_REGISTRY",
    "DatasetSpec",
    "SPECIAL_TOKENS",
    "get_dataset_spec",
    "load_tokenizer",
    "read_tokenizer_metadata",
    "tokenizer_fingerprint",
    "train_tokenizer",
]
