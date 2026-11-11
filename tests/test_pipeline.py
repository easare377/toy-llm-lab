from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.checkpoint_utils import (
    capture_random_states,
    CheckpointCompatibilityError,
    load_for_continued_pretraining,
    restore_random_states,
    resume_training,
    save_training_checkpoint,
)
from src.data_loader import (
    ExhaustiveDatasetBatcher,
    MultiDatasetBatcher,
    PreparedDataset,
    discover_prepared_datasets,
)
from src.data_preparation import prepare_dataset
from src.dataset_registry import DATASET_REGISTRY, _hydrate_records_bounded
from src.model import ModelConfig, build_model
from src.project_cleanup import (
    CONFIRMATION_PHRASE,
    UnsafeCleanupTarget,
    build_cleanup_plan,
    build_full_reset_plan,
    execute_cleanup,
)
from src.tokenizer_utils import (
    TokenizerCompatibilityError,
    load_tokenizer,
    tokenizer_fingerprint,
    train_tokenizer,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_rng_restore_normalizes_saved_tensor_dtype_and_device():
    states = capture_random_states()
    states["torch_cpu"] = states["torch_cpu"].to(dtype=torch.int64)
    if "torch_cuda" in states:
        states["torch_cuda"] = [
            state.to(device="cuda", dtype=torch.int64)
            for state in states["torch_cuda"]
        ]
    restore_random_states(states)
    assert torch.get_rng_state().dtype == torch.uint8


def test_specialized_dataset_registry_and_bounded_hydration():
    assert DATASET_REGISTRY["cosmopedia_v2"].config == "cosmopedia-v2"
    assert DATASET_REGISTRY["finemath"].config == "finemath-4plus"
    stack = DATASET_REGISTRY["stack_edu_python"]
    assert stack.config == "Python"
    assert stack.content_hydrator == "software_heritage_s3_gzip"

    records = [{"blob_id": str(index)} for index in range(8)]
    hydrated = list(
        _hydrate_records_bounded(
            records,
            lambda record: f"source-{record['blob_id']}",
            max_workers=2,
            prefetch=3,
        )
    )
    assert [record["blob_id"] for record in hydrated] == [str(i) for i in range(8)]
    assert [record["text"] for record in hydrated] == [f"source-{i}" for i in range(8)]


def test_existing_tokenizer_load_encode_decode():
    preferred = PROJECT_ROOT / "tokenizers" / "general_bpe_16k" / "tokenizer.json"
    legacy = PROJECT_ROOT / "toy_llm_tokenizer" / "tokenizer.json"
    path = preferred if preferred.is_file() else legacy
    assert path.is_file(), "Run the tokenizer notebook before testing project artifacts."
    tokenizer, metadata = load_tokenizer(path)
    text = "Machine learning models learn patterns from data."
    encoded = tokenizer.encode(text)
    assert encoded.ids
    assert tokenizer.decode(encoded.ids) == text
    assert bool(metadata.get("legacy_unregistered")) is (path == legacy)
    assert metadata["tokenizer_fingerprint"] == tokenizer_fingerprint(path)


def test_multi_dataset_tokenizer_training_and_metadata(tokenizer_bundle):
    path, tokenizer, metadata = tokenizer_bundle
    assert path.exists()
    assert (path.parent / "metadata.json").exists()
    assert tokenizer.get_vocab_size() <= 300
    assert metadata["dataset_sampling"]["document_quotas"] == {
        "mock_a": 10,
        "mock_b": 30,
    }
    assert metadata["tokenizer_fingerprint"] == tokenizer_fingerprint(path)
    loaded, loaded_metadata = load_tokenizer(path)
    assert loaded.encode("friendly robot").ids
    assert loaded_metadata["tokenizer_fingerprint"] == metadata["tokenizer_fingerprint"]


def test_preparation_skip_and_second_dataset(
    tmp_path, tokenizer_bundle, mock_records, mock_registry
):
    tokenizer_path, _, metadata = tokenizer_bundle
    root = tmp_path / "datasets"
    first = prepare_dataset(
        dataset_name="mock_a",
        tokenizer_path=tokenizer_path,
        output_root=root,
        train_token_target=96,
        validation_token_target=48,
        source_records=mock_records,
        show_progress=False,
    )
    first_metadata_before = (first.output_dir / "metadata.json").read_bytes()
    skipped = prepare_dataset(
        dataset_name="mock_a",
        tokenizer_path=tokenizer_path,
        output_root=root,
        train_token_target=96,
        validation_token_target=48,
        source_records=mock_records,
        show_progress=False,
    )
    assert skipped.status == "skipped"

    second = prepare_dataset(
        dataset_name="mock_b",
        tokenizer_path=tokenizer_path,
        output_root=root,
        train_token_target=96,
        validation_token_target=48,
        source_records=mock_records,
        show_progress=False,
    )
    assert second.status == "prepared"
    assert (first.output_dir / "metadata.json").read_bytes() == first_metadata_before
    discovered = discover_prepared_datasets(
        root, metadata["tokenizer_fingerprint"], verify_hashes=True
    )
    assert set(discovered) == {"mock_a", "mock_b"}


def test_same_dataset_different_tokenizers_and_mismatch_rejection(
    tmp_path, tokenizer_bundle, mock_records, mock_registry
):
    tokenizer_path, _, first_metadata = tokenizer_bundle
    second_dir = tmp_path / "tokenizers" / "other_bpe"
    _, second_metadata = train_tokenizer(
        tokenizer_name="other_bpe",
        dataset_names=["mock_a"],
        output_dir=second_dir,
        vocab_size=280,
        max_training_documents=20,
        min_document_length=1,
        min_frequency=1,
        seed=99,
        source_iterables={
            "mock_a": ["Completely different vocabulary about oceans and maps."] * 30
        },
    )
    root = tmp_path / "prepared"
    first = prepare_dataset(
        dataset_name="mock_a",
        tokenizer_path=tokenizer_path,
        tokenizer_name="first",
        output_root=root,
        train_token_target=64,
        validation_token_target=32,
        source_records=mock_records,
        show_progress=False,
    )
    second = prepare_dataset(
        dataset_name="mock_a",
        tokenizer_path=second_dir / "tokenizer.json",
        tokenizer_name="second",
        output_root=root,
        train_token_target=64,
        validation_token_target=32,
        source_records=mock_records,
        show_progress=False,
    )
    assert first.output_dir != second.output_dir
    assert first_metadata["tokenizer_fingerprint"] != second_metadata["tokenizer_fingerprint"]

    with pytest.raises(TokenizerCompatibilityError):
        prepare_dataset(
            dataset_name="mock_a",
            tokenizer_path=second_dir / "tokenizer.json",
            tokenizer_name="first",
            output_root=root,
            train_token_target=64,
            validation_token_target=32,
            source_records=mock_records,
            show_progress=False,
        )


def test_memmap_weighted_sampling_and_shift(
    tmp_path, tokenizer_bundle, mock_records, mock_registry
):
    tokenizer_path, _, metadata = tokenizer_bundle
    root = tmp_path / "datasets"
    for name in ("mock_a", "mock_b"):
        prepare_dataset(
            dataset_name=name,
            tokenizer_path=tokenizer_path,
            output_root=root,
            train_token_target=256,
            validation_token_target=128,
            source_records=mock_records,
            show_progress=False,
        )
    prepared = discover_prepared_datasets(root, metadata["tokenizer_fingerprint"])
    batcher = MultiDatasetBatcher(
        prepared,
        block_size=8,
        batch_size=4,
        dataset_weights={"mock_a": 0.8, "mock_b": 0.2},
        seed=123,
    )
    counts = {"mock_a": 0, "mock_b": 0}
    for _ in range(500):
        counts[batcher.sample_dataset_name()] += 1
    assert 0.72 < counts["mock_a"] / 500 < 0.88
    x, y = batcher.get_batch("train", dataset_name="mock_a")
    assert x.shape == y.shape == (4, 8)
    assert torch.equal(x[:, 1:], y[:, :-1])
    fixed_a = batcher.get_fixed_validation_batch("mock_a", 3)
    fixed_b = batcher.get_fixed_validation_batch("mock_a", 3)
    assert torch.equal(fixed_a[0], fixed_b[0])


def test_exhaustive_batcher_consumes_all_tokens_and_resumes_exactly(tmp_path):
    prepared = {}
    expected_targets = {}
    for name, values in {
        "first": np.arange(18, dtype=np.uint32),
        "second": np.arange(100, 111, dtype=np.uint32),
    }.items():
        directory = tmp_path / name
        directory.mkdir()
        train_path = directory / "train.bin"
        validation_path = directory / "validation.bin"
        values.tofile(train_path)
        values[:4].tofile(validation_path)
        prepared[name] = PreparedDataset(
            name=name,
            directory=directory,
            train_path=train_path,
            validation_path=validation_path,
            metadata={
                "training_tokens": len(values),
                "validation_tokens": 4,
            },
        )
        expected_targets[name] = values[1:].astype(np.int64).tolist()

    batcher = ExhaustiveDatasetBatcher(
        prepared,
        block_size=8,
        seed=123,
    )
    consumed = {name: [] for name in prepared}
    for _ in range(2):
        x, y = batcher.get_batch()
        consumed[batcher.last_dataset].extend(y.flatten().tolist())
        assert torch.equal(x[:, 1:], y[:, :-1])
    saved_state = batcher.state_dict()

    first_remainder = []
    while not batcher.exhausted:
        x, y = batcher.get_batch()
        name = batcher.last_dataset
        values = y.flatten().tolist()
        consumed[name].extend(values)
        first_remainder.append((name, x.tolist(), y.tolist()))

    assert consumed == expected_targets
    assert batcher.consumed_target_tokens == 27
    assert batcher.progress()["fraction"] == 1.0
    with pytest.raises(StopIteration):
        batcher.get_batch()

    resumed = ExhaustiveDatasetBatcher(prepared, block_size=8, seed=999)
    resumed.load_state_dict(saved_state)
    second_remainder = []
    while not resumed.exhausted:
        x, y = resumed.get_batch()
        second_remainder.append(
            (resumed.last_dataset, x.tolist(), y.tolist())
        )
    assert second_remainder == first_remainder


def test_deterministic_document_level_split(tmp_path, tokenizer_bundle, mock_registry):
    tokenizer_path, _, _ = tokenizer_bundle
    records = {
        "train": [
            {
                "id": str(index),
                "text": f"Single split document {index} contains deterministic content.",
            }
            for index in range(300)
        ]
    }
    outputs = []
    for run in ("one", "two"):
        result = prepare_dataset(
            dataset_name="mock_single",
            tokenizer_path=tokenizer_path,
            output_root=tmp_path / run,
            train_token_target=128,
            validation_token_target=96,
            validation_fraction=0.25,
            random_seed=123,
            source_records=records,
            show_progress=False,
        )
        outputs.append(result.output_dir)
    assert (outputs[0] / "train.bin").read_bytes() == (outputs[1] / "train.bin").read_bytes()
    assert (outputs[0] / "validation.bin").read_bytes() == (
        outputs[1] / "validation.bin"
    ).read_bytes()


def test_model_forward_backward_and_checkpoint_resume(tmp_path, tokenizer_bundle):
    _, _, tokenizer_metadata = tokenizer_bundle
    config = ModelConfig(
        vocab_size=300,
        d_model=16,
        n_heads=4,
        n_layers=1,
        d_ff=32,
        max_seq_len=16,
        dropout=0.0,
        gradient_checkpointing=True,
    )
    model = build_model(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(0, config.vocab_size, (2, 8))
    y = torch.randint(0, config.vocab_size, (2, 8))
    _, loss = model(x, y)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    optimizer.step()

    from conftest import DummyScaler

    scaler = DummyScaler()
    checkpoint_path = tmp_path / "checkpoints" / "run" / "latest.pt"
    save_training_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        step=7,
        history={"step": [7], "train_loss": [float(loss.detach())]},
        model_config=config.to_dict(),
        tokenizer_fingerprint=tokenizer_metadata["tokenizer_fingerprint"],
        training_datasets=["mock_a"],
        dataset_weights={"mock_a": 1.0},
    )

    continued_model = build_model(config)
    loaded = load_for_continued_pretraining(
        checkpoint_path,
        model=continued_model,
        expected_tokenizer_fingerprint=tokenizer_metadata["tokenizer_fingerprint"],
        expected_model_config=config.to_dict(),
    )
    assert loaded["step"] == 7

    resumed_model = build_model(config)
    resumed_optimizer = torch.optim.AdamW(resumed_model.parameters(), lr=1e-3)
    resumed_scaler = DummyScaler()
    resumed = resume_training(
        checkpoint_path,
        model=resumed_model,
        optimizer=resumed_optimizer,
        scaler=resumed_scaler,
        expected_tokenizer_fingerprint=tokenizer_metadata["tokenizer_fingerprint"],
        expected_model_config=config.to_dict(),
        expected_training_datasets=["mock_a"],
        expected_dataset_weights={"mock_a": 1.0},
    )
    assert resumed["step"] == 7
    assert resumed_scaler.value == 1

    with pytest.raises(CheckpointCompatibilityError):
        load_for_continued_pretraining(
            checkpoint_path,
            model=build_model(config),
            expected_tokenizer_fingerprint="0" * 64,
            expected_model_config=config.to_dict(),
        )


def test_cleanup_dry_run_confirmation_and_unsafe_paths(tmp_path):
    artifact = tmp_path / "tokenizers" / "old" / "tokenizer.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("{}", encoding="utf-8")
    plan = build_cleanup_plan(tmp_path, {"tokenizers": ["old"]})
    dry_run = execute_cleanup(plan, dry_run=True)
    assert dry_run["status"] == "dry_run"
    assert artifact.exists()
    assert Path(dry_run["report_path"]).exists()

    with pytest.raises(PermissionError):
        execute_cleanup(plan, dry_run=False, confirmation="wrong")
    assert artifact.exists()
    result = execute_cleanup(
        plan,
        dry_run=False,
        confirmation=CONFIRMATION_PHRASE,
    )
    assert result["status"] == "deleted"
    assert not artifact.exists()

    with pytest.raises(UnsafeCleanupTarget):
        build_cleanup_plan(tmp_path, {"tokenizers": ["../outside"]})


def test_full_reset_includes_legacy_and_new_artifacts_but_protects_source(tmp_path):
    artifact_roots = [
        "toy_llm_tokenizer",
        "toy_llm_data",
        "tokenizers",
        "datasets",
        "datasets_sft",
        "checkpoints",
        "outputs",
    ]
    for directory in artifact_roots:
        artifact = tmp_path / directory / "generated.bin"
        artifact.parent.mkdir(parents=True)
        artifact.write_bytes(b"generated")
    notebook = tmp_path / "01_tokenizer.ipynb"
    source_module = tmp_path / "src" / "model.py"
    source_module.parent.mkdir()
    notebook.write_text("source", encoding="utf-8")
    source_module.write_text("source", encoding="utf-8")

    plan = build_full_reset_plan(tmp_path)
    assert {Path(entry.path).name for entry in plan.entries} == set(artifact_roots)
    preview = execute_cleanup(plan, dry_run=True)
    assert preview["status"] == "dry_run"
    assert all((tmp_path / directory).exists() for directory in artifact_roots)

    execute_cleanup(
        plan,
        dry_run=False,
        confirmation=CONFIRMATION_PHRASE,
    )
    assert all(not (tmp_path / directory).exists() for directory in artifact_roots)
    assert notebook.exists()
    assert source_module.exists()
