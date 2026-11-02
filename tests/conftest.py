from __future__ import annotations

from pathlib import Path

import pytest

from src.dataset_registry import DATASET_REGISTRY, DatasetSpec
from src.tokenizer_utils import train_tokenizer


@pytest.fixture
def mock_registry(monkeypatch):
    for name in ("mock_a", "mock_b"):
        monkeypatch.setitem(
            DATASET_REGISTRY,
            name,
            DatasetSpec(
                name=name,
                display_name=name,
                path=f"local/{name}",
                config=None,
                text_field="text",
                train_split="train",
                validation_split="validation",
            ),
        )
    monkeypatch.setitem(
        DATASET_REGISTRY,
        "mock_single",
        DatasetSpec(
            name="mock_single",
            display_name="mock_single",
            path="local/mock_single",
            config=None,
            text_field="text",
            id_field="id",
            train_split="train",
            validation_split=None,
        ),
    )
    return DATASET_REGISTRY


@pytest.fixture
def tokenizer_bundle(tmp_path: Path, mock_registry):
    sources = {
        "mock_a": [
            "Once upon a time a small fox learned to read books." for _ in range(40)
        ],
        "mock_b": [
            "Science explains stars, plants, weather, and friendly robots." for _ in range(40)
        ],
    }
    output = tmp_path / "tokenizers" / "test_bpe"
    tokenizer, metadata = train_tokenizer(
        tokenizer_name="test_bpe",
        dataset_names=["mock_a", "mock_b"],
        dataset_weights={"mock_a": 0.25, "mock_b": 0.75},
        output_dir=output,
        vocab_size=300,
        max_training_documents=40,
        min_document_length=1,
        min_frequency=1,
        seed=7,
        source_iterables=sources,
    )
    return output / "tokenizer.json", tokenizer, metadata


@pytest.fixture
def mock_records():
    return {
        "train": [
            {"text": f"Training document number {index} has enough useful words."}
            for index in range(100)
        ],
        "validation": [
            {"text": f"Validation document number {index} checks the pipeline."}
            for index in range(100)
        ],
    }


class DummyScaler:
    def __init__(self):
        self.value = 1

    def state_dict(self):
        return {"value": self.value}

    def load_state_dict(self, state):
        self.value = state["value"]
