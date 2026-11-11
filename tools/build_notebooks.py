"""Build the notebook front ends from readable cell source strings."""

from __future__ import annotations

import json
import textwrap
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def source(text: str) -> list[str]:
    value = textwrap.dedent(text).strip("\n") + "\n"
    return value.splitlines(keepends=True)


def markdown(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": uuid.uuid4().hex[:8],
        "metadata": {},
        "source": source(text),
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": uuid.uuid4().hex[:8],
        "metadata": {},
        "outputs": [],
        "source": source(text),
    }


def notebook(cells: list[dict], old_path: Path) -> dict:
    metadata_source = old_path if old_path.exists() else ROOT / "02_prepare_data.ipynb"
    old = json.loads(metadata_source.read_text(encoding="utf-8"))
    return {
        "cells": cells,
        "metadata": old.get("metadata", {}),
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write_notebook(name: str, cells: list[dict]) -> None:
    path = ROOT / name
    payload = notebook(cells, path)
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


tokenizer_cells = [
    markdown(
        """
        # 01 — Versioned tokenizer workflow

        This notebook only loads or trains a tokenizer. It never prepares GPT
        datasets or trains a model. The preserved legacy tokenizer remains at
        `toy_llm_tokenizer/tokenizer.json` and is never overwritten automatically.
        """
    ),
    code(
        """
        from pathlib import Path

        # =============================
        # TOKENIZER CONFIGURATION
        # =============================
        TOKENIZER_MODE = "load"  # "load" or "train"

        # Load mode: point to any existing tokenizer.json.
        TOKENIZER_PATH = Path("toy_llm_tokenizer/tokenizer.json")

        # Train mode: creates tokenizers/<name>/tokenizer.json + metadata.json.
        TOKENIZER_NAME = "general_bpe_16k"
        VOCAB_SIZE = 16_000
        TOKENIZER_DATASETS = ["tinystories", "wikipedia", "fineweb_edu"]
        TOKENIZER_DATASET_WEIGHTS = {
            "tinystories": 0.2,
            "wikipedia": 0.4,
            "fineweb_edu": 0.4,
        }
        MAX_TRAINING_DOCUMENTS = 100_000
        MIN_DOCUMENT_LENGTH = 100
        MIN_FREQUENCY = 2
        RANDOM_SEED = 42
        TOKENIZER_OUTPUT_DIR = Path("tokenizers") / TOKENIZER_NAME
        OVERWRITE_TOKENIZER = False

        assert TOKENIZER_MODE in {"load", "train"}
        """
    ),
    code(
        """
        from src.dataset_registry import describe_registry
        from src.tokenizer_utils import (
            inspect_tokenizer,
            load_tokenizer,
            train_tokenizer,
        )

        print("Available dataset adapters:")
        for item in describe_registry():
            print(
                f"- {item['name']}: {item['path']}"
                f" ({item['config'] or 'default'}) | text={item['text_field']}"
            )
        """
    ),
    code(
        """
        if TOKENIZER_MODE == "load":
            tokenizer, tokenizer_metadata = load_tokenizer(TOKENIZER_PATH)
            print(f"Loaded tokenizer without modifying it: {TOKENIZER_PATH}")
        else:
            tokenizer, tokenizer_metadata = train_tokenizer(
                tokenizer_name=TOKENIZER_NAME,
                dataset_names=TOKENIZER_DATASETS,
                dataset_weights=TOKENIZER_DATASET_WEIGHTS,
                output_dir=TOKENIZER_OUTPUT_DIR,
                vocab_size=VOCAB_SIZE,
                max_training_documents=MAX_TRAINING_DOCUMENTS,
                min_document_length=MIN_DOCUMENT_LENGTH,
                min_frequency=MIN_FREQUENCY,
                seed=RANDOM_SEED,
                overwrite=OVERWRITE_TOKENIZER,
            )
            TOKENIZER_PATH = TOKENIZER_OUTPUT_DIR / "tokenizer.json"
            print(f"Saved new tokenizer: {TOKENIZER_PATH}")
            print(
                "Next, use this TOKENIZER_PATH in 02_prepare_data.ipynb and "
                "03_model_architecture.ipynb."
            )

        print("Tokenizer fingerprint:", tokenizer_metadata["tokenizer_fingerprint"])
        if tokenizer_metadata.get("legacy_unregistered"):
            print(
                "Legacy tokenizer metadata was derived in memory. This fingerprint "
                "does not automatically prove old binaries/checkpoints compatible."
            )
        """
    ),
    code(
        """
        inspection = inspect_tokenizer(tokenizer)
        print("Vocabulary size:", inspection["vocabulary_size"])
        print("Special token IDs:", inspection["special_token_ids"])
        print("First vocabulary entries by ID:")
        print(inspection["first_tokens_by_id"])
        """
    ),
    code(
        """
        sample_text = "Machine learning models learn patterns from data."
        encoded = tokenizer.encode(sample_text, add_special_tokens=False)
        decoded = tokenizer.decode(encoded.ids)
        safe_tokens = [
            token.encode("unicode_escape").decode("ascii")
            for token in encoded.tokens
        ]

        print("Original:", sample_text)
        print("Tokens:", safe_tokens)
        print("Token IDs:", encoded.ids)
        print("Decoded:", decoded)
        assert decoded == sample_text
        """
    ),
    markdown(
        """
        ## Manual project reset / cleanup

        This cell is disabled by default. The first run should keep `DRY_RUN=True`.
        Deletion requires both `DRY_RUN=False` and the exact confirmation phrase.
        Cleanup never runs as a side effect of tokenizer loading or training.
        """
    ),
    code(
        """
        # Select categories. Optional name lists limit deletion to individual items.
        # RESET_EVERYTHING includes legacy + versioned artifacts for a clean rerun.
        RESET_EVERYTHING = False
        RESET_LEGACY_TOKENIZER = False
        RESET_LEGACY_DATA = False
        RESET_TOKENIZERS = False
        RESET_PREPARED_DATA = False
        RESET_CHECKPOINTS = False
        RESET_TRAINING_OUTPUTS = False

        TOKENIZERS_TO_DELETE = []        # e.g. ["general_bpe_16k"]
        PREPARED_DATA_TO_DELETE = []     # e.g. ["wikipedia/general_bpe_16k"]
        CHECKPOINT_RUNS_TO_DELETE = []   # e.g. ["general_gpt_v1"]
        TRAINING_OUTPUTS_TO_DELETE = []  # e.g. ["general_gpt_v1"]

        DRY_RUN = True
        CONFIRM_RESET = ""
        """
    ),
    code(
        """
        # Reload during notebook development so an already-running kernel sees
        # newly added cleanup helpers without requiring a full kernel restart.
        import importlib
        import src.project_cleanup as project_cleanup

        project_cleanup = importlib.reload(project_cleanup)
        build_cleanup_plan = project_cleanup.build_cleanup_plan
        build_full_reset_plan = project_cleanup.build_full_reset_plan
        execute_cleanup = project_cleanup.execute_cleanup

        selections = {}
        if RESET_LEGACY_TOKENIZER:
            selections["legacy_tokenizer"] = None
        if RESET_LEGACY_DATA:
            selections["legacy_data"] = None
        if RESET_TOKENIZERS:
            selections["tokenizers"] = TOKENIZERS_TO_DELETE or None
        if RESET_PREPARED_DATA:
            selections["prepared_data"] = PREPARED_DATA_TO_DELETE or None
        if RESET_CHECKPOINTS:
            selections["checkpoints"] = CHECKPOINT_RUNS_TO_DELETE or None
        if RESET_TRAINING_OUTPUTS:
            selections["training_outputs"] = TRAINING_OUTPUTS_TO_DELETE or None

        if RESET_EVERYTHING:
            reset_plan = build_full_reset_plan(Path.cwd())
            print("FULL RESET selected: all legacy and versioned artifacts are included.")
        elif selections:
            reset_plan = build_cleanup_plan(Path.cwd(), selections)
        else:
            reset_plan = None

        if reset_plan is None:
            print("Cleanup disabled. No artifact categories selected.")
        else:
            for entry in reset_plan.entries:
                print(f"[{entry.category}] {entry.path} | exists={entry.exists}")
            reset_result = execute_cleanup(
                reset_plan,
                dry_run=DRY_RUN,
                confirmation=CONFIRM_RESET,
            )
            print("Cleanup status:", reset_result["status"])
            print("Saved report:", reset_result["report_path"])
            if RESET_EVERYTHING:
                print(
                    "Full reset removes all tokenizer, prepared-data, checkpoint, "
                    "and experiment-output artifacts listed above."
                )
            elif RESET_TOKENIZERS or RESET_LEGACY_TOKENIZER:
                print(
                    "Warning: removing a tokenizer can make associated prepared "
                    "datasets and checkpoints unusable; they are not deleted automatically."
                )
        """
    ),
]


preparation_cells = [
    markdown(
        """
        # 02 — Tokenizer-independent dataset preparation

        This notebook loads an existing tokenizer and prepares selected datasets.
        It never trains or modifies a tokenizer. Outputs are written incrementally
        and become discoverable only after an atomic, completed metadata manifest.
        """
    ),
    code(
        """
        from pathlib import Path

        # =============================
        # DATA PREPARATION CONFIGURATION
        # =============================
        PREFERRED_TOKENIZER_PATH = Path("tokenizers/general_bpe_16k/tokenizer.json")
        LEGACY_TOKENIZER_PATH = Path("toy_llm_tokenizer/tokenizer.json")
        TOKENIZER_PATH = (
            PREFERRED_TOKENIZER_PATH
            if PREFERRED_TOKENIZER_PATH.is_file()
            else LEGACY_TOKENIZER_PATH
        )
        PREPARE_DATASETS = ["tinystories", "wikipedia", "fineweb_edu"]

        TRAIN_TOKEN_TARGETS = {
            # 10B total tokens for the 500M-class experiment. At uint32 this
            # requires about 40 GB for the training binaries alone.
            # TinyStories exhausts at about 485.3M/4.88M with this tokenizer
            # and filtering, so leave headroom below the observed maximum.
            "tinystories": 480_000_000,
            "wikipedia": 2_000_000_000,
            "fineweb_edu": 7_520_000_000,
        }
        VAL_TOKEN_TARGETS = {
            "tinystories": 4_500_000,
            "wikipedia": 10_000_000,
            "fineweb_edu": 10_000_000,
        }

        DATASET_OUTPUT_ROOT = Path("datasets")
        SOURCE_REVISIONS = {
            "tinystories": None,
            "wikipedia": None,
            "fineweb_edu": None,
        }  # Set a Hugging Face commit SHA here for fully pinned source data.
        # Existing smaller binaries must be replaced to reach the new targets.
        # Replacement is atomic: the old directory remains until the new one
        # is fully prepared and validated.
        SKIP_EXISTING = False
        OVERWRITE_EXISTING = True
        RANDOM_SEED = 42
        VALIDATION_FRACTION = 0.02
        MIN_DOCUMENT_LENGTH = 20
        INCLUDE_WIKIPEDIA_TITLES = True

        # Explicit switch prevents a notebook run from starting large downloads.
        RUN_PREPARATION = False
        """
    ),
    code(
        """
        from src.dataset_registry import describe_registry
        from src.tokenizer_utils import load_tokenizer

        if not TOKENIZER_PATH.is_file():
            raise FileNotFoundError(
                "No trained tokenizer is available. Run 01_tokenizer.ipynb with "
                "TOKENIZER_MODE='train' first, then set TOKENIZER_PATH here to its "
                "saved tokenizer.json. Expected default scratch path: "
                f"{PREFERRED_TOKENIZER_PATH}"
            )
        tokenizer, tokenizer_metadata = load_tokenizer(TOKENIZER_PATH)
        tokenizer_fingerprint = tokenizer_metadata["tokenizer_fingerprint"]
        tokenizer_name = tokenizer_metadata["tokenizer_name"]

        print("Tokenizer:", TOKENIZER_PATH)
        print("Name:", tokenizer_name)
        print("Vocabulary size:", tokenizer.get_vocab_size())
        print("Fingerprint:", tokenizer_fingerprint)
        print("\\nDataset registry:")
        for item in describe_registry():
            print(
                f"- {item['name']}: path={item['path']}, config={item['config']}, "
                f"train={item['train_split']}, validation={item['validation_split']}"
            )
        """
    ),
    code(
        """
        from src.data_loader import discover_prepared_datasets

        already_available = discover_prepared_datasets(
            DATASET_OUTPUT_ROOT,
            tokenizer_fingerprint,
            verify_hashes=False,
        )
        if already_available:
            print("Already prepared and compatible:")
            for name, item in already_available.items():
                print(
                    f"- {name}: train={item.training_tokens:,}, "
                    f"validation={item.validation_tokens:,}"
                )
        else:
            print("No completed compatible prepared datasets found yet.")
        """
    ),
    code(
        """
        from src.data_preparation import prepare_dataset

        preparation_results = []
        if not RUN_PREPARATION:
            print("Preparation is disabled. Set RUN_PREPARATION=True when ready.")
        else:
            for dataset_name in PREPARE_DATASETS:
                print(f"\\nPreparing {dataset_name}...")
                result = prepare_dataset(
                    dataset_name=dataset_name,
                    tokenizer_path=TOKENIZER_PATH,
                    tokenizer_name=tokenizer_name,
                    output_root=DATASET_OUTPUT_ROOT,
                    train_token_target=TRAIN_TOKEN_TARGETS[dataset_name],
                    validation_token_target=VAL_TOKEN_TARGETS[dataset_name],
                    skip_existing=SKIP_EXISTING,
                    overwrite_existing=OVERWRITE_EXISTING,
                    random_seed=RANDOM_SEED,
                    validation_fraction=VALIDATION_FRACTION,
                    include_title=(
                        dataset_name == "wikipedia" and INCLUDE_WIKIPEDIA_TITLES
                    ),
                    minimum_document_length=MIN_DOCUMENT_LENGTH,
                    source_revision=SOURCE_REVISIONS.get(dataset_name),
                )
                preparation_results.append(result)
                print(
                    f"{dataset_name}: {result.status}; "
                    f"train={result.metadata['training_tokens']:,}; "
                    f"validation={result.metadata['validation_tokens']:,}"
                )
        """
    ),
    code(
        """
        # Re-scan after preparation. Only completed exact-fingerprint matches appear.
        compatible = discover_prepared_datasets(
            DATASET_OUTPUT_ROOT,
            tokenizer_fingerprint,
            verify_hashes=False,
        )
        for name, item in compatible.items():
            print(
                f"{name:14s} | train {item.training_tokens:>12,} | "
                f"validation {item.validation_tokens:>10,} | {item.directory}"
            )
        """
    ),
    markdown(
        """
        ## Optional legacy TinyStories assessment and registration

        Range checks can disprove compatibility but cannot prove token-ID meaning.
        Assessment never registers data. Registration requires an independently
        established fingerprint and an explicit confirmation phrase; it records
        existing files in place instead of copying multi-gigabyte binaries.
        """
    ),
    code(
        """
        from src.data_preparation import assess_legacy_tinystories, register_legacy_dataset

        ASSESS_LEGACY_TINYSTORIES = False
        REGISTER_LEGACY_TINYSTORIES = False
        LEGACY_DIR = Path("toy_llm_data")
        CONFIRMED_LEGACY_FINGERPRINT = ""
        LEGACY_CONFIRMATION = ""

        if ASSESS_LEGACY_TINYSTORIES:
            legacy_report = assess_legacy_tinystories(LEGACY_DIR, TOKENIZER_PATH)
            print(legacy_report)

        if REGISTER_LEGACY_TINYSTORIES:
            legacy_result = register_legacy_dataset(
                legacy_dir=LEGACY_DIR,
                dataset_name="tinystories",
                tokenizer_path=TOKENIZER_PATH,
                output_root=DATASET_OUTPUT_ROOT,
                registered_name="legacy_toy_llm",
                confirmed_tokenizer_fingerprint=CONFIRMED_LEGACY_FINGERPRINT,
                confirmation=LEGACY_CONFIRMATION,
            )
            print("Legacy registration:", legacy_result.output_dir)
        """
    ),
]


preparation2_cells = [
    markdown(
        """
        # 02b — Prepare specialized continuation-pretraining datasets

        This notebook reuses the existing `general_bpe_16k` tokenizer and prepares
        only Cosmopedia v2, FineMath-4plus, and Stack-Edu Python. It does not
        re-tokenize or overwrite TinyStories, Wikipedia, or FineWeb-Edu.

        Stack-Edu publishes metadata and Software Heritage blob IDs rather than
        source text in its Parquet files. The shared loader hydrates those blobs
        concurrently from Software Heritage's public S3 bucket. This makes the
        Python portion slower and more network-intensive than the other sources.
        """
    ),
    code(
        """
        import os
        from pathlib import Path

        # =========================================
        # SPECIALIZED DATA PREPARATION CONFIGURATION
        # =========================================
        TOKENIZER_PATH = Path("tokenizers/general_bpe_16k/tokenizer.json")
        PREPARE_DATASETS = [
            "cosmopedia_v2",
            "finemath",
            "stack_edu_python",
        ]

        # Two billion additional prepared tokens (~8 GB as uint32).
        TRAIN_TOKEN_TARGETS = {
            "cosmopedia_v2": 1_000_000_000,
            "finemath": 500_000_000,
            "stack_edu_python": 500_000_000,
        }
        VAL_TOKEN_TARGETS = {
            "cosmopedia_v2": 5_000_000,
            "finemath": 5_000_000,
            "stack_edu_python": 5_000_000,
        }

        DATASET_OUTPUT_ROOT = Path("datasets")
        SOURCE_REVISIONS = {
            "cosmopedia_v2": None,
            "finemath": None,
            "stack_edu_python": None,
        }  # Replace None with Hugging Face commit SHAs for pinned inputs.

        SKIP_EXISTING = True
        OVERWRITE_EXISTING = False
        RANDOM_SEED = 42
        VALIDATION_FRACTION = 0.01
        MIN_DOCUMENT_LENGTH = 20

        # Stack-Edu fetches source blobs from public S3. Reduce this if the
        # connection is unstable; increase cautiously to trade bandwidth for speed.
        STACK_EDU_FETCH_WORKERS = 16
        os.environ["STACK_EDU_FETCH_WORKERS"] = str(STACK_EDU_FETCH_WORKERS)

        # Nothing downloads until this is explicitly enabled.
        RUN_PREPARATION = False
        """
    ),
    code(
        """
        from src.dataset_registry import describe_registry
        from src.tokenizer_utils import load_tokenizer

        if not TOKENIZER_PATH.is_file():
            raise FileNotFoundError(
                f"Tokenizer not found: {TOKENIZER_PATH}. Run 01_tokenizer.ipynb first."
            )

        tokenizer, tokenizer_metadata = load_tokenizer(TOKENIZER_PATH)
        tokenizer_fingerprint = tokenizer_metadata["tokenizer_fingerprint"]
        tokenizer_name = tokenizer_metadata["tokenizer_name"]
        registered = {item["name"]: item for item in describe_registry()}
        missing_registry_entries = [
            name for name in PREPARE_DATASETS if name not in registered
        ]
        if missing_registry_entries:
            raise KeyError(f"Datasets are not registered: {missing_registry_entries}")

        print("Tokenizer:", TOKENIZER_PATH)
        print("Name:", tokenizer_name)
        print("Vocabulary size:", tokenizer.get_vocab_size())
        print("Fingerprint:", tokenizer_fingerprint)
        print("\\nSelected specialized sources:")
        for name in PREPARE_DATASETS:
            item = registered[name]
            print(f"- {name}: {item['path']} / {item['config']}")
        """
    ),
    code(
        """
        from src.data_loader import discover_prepared_datasets

        already_available = discover_prepared_datasets(
            DATASET_OUTPUT_ROOT,
            tokenizer_fingerprint,
            verify_hashes=False,
        )
        print("Prepared specialized datasets already available:")
        found_any = False
        for name in PREPARE_DATASETS:
            if name in already_available:
                found_any = True
                item = already_available[name]
                print(
                    f"- {name}: train={item.training_tokens:,}, "
                    f"validation={item.validation_tokens:,}"
                )
        if not found_any:
            print("- none")
        """
    ),
    markdown(
        """
        ## Prepare selected datasets

        Keep `OVERWRITE_EXISTING=False` to protect completed artifacts. If a run is
        interrupted, the completed old datasets remain intact. Stack-Edu requires
        `boto3` (included in `requirements.txt`) and many public S3 requests.
        """
    ),
    code(
        """
        from src.data_preparation import prepare_dataset

        preparation_results = []
        if not RUN_PREPARATION:
            print("Preparation is disabled. Set RUN_PREPARATION=True when ready.")
        else:
            if "stack_edu_python" in PREPARE_DATASETS:
                try:
                    import boto3  # noqa: F401
                except ImportError as exc:
                    raise ImportError(
                        "Install the updated requirements before Stack-Edu: "
                        "pip install -r requirements.txt"
                    ) from exc

            for dataset_name in PREPARE_DATASETS:
                print(f"\\nPreparing {dataset_name}...")
                result = prepare_dataset(
                    dataset_name=dataset_name,
                    tokenizer_path=TOKENIZER_PATH,
                    tokenizer_name=tokenizer_name,
                    output_root=DATASET_OUTPUT_ROOT,
                    train_token_target=TRAIN_TOKEN_TARGETS[dataset_name],
                    validation_token_target=VAL_TOKEN_TARGETS[dataset_name],
                    skip_existing=SKIP_EXISTING,
                    overwrite_existing=OVERWRITE_EXISTING,
                    random_seed=RANDOM_SEED,
                    validation_fraction=VALIDATION_FRACTION,
                    minimum_document_length=MIN_DOCUMENT_LENGTH,
                    source_revision=SOURCE_REVISIONS.get(dataset_name),
                )
                preparation_results.append(result)
                print(
                    f"{dataset_name}: {result.status}; "
                    f"train={result.metadata['training_tokens']:,}; "
                    f"validation={result.metadata['validation_tokens']:,}"
                )
        """
    ),
    code(
        """
        compatible = discover_prepared_datasets(
            DATASET_OUTPUT_ROOT,
            tokenizer_fingerprint,
            verify_hashes=False,
        )
        print("Compatible specialized outputs:")
        for name in PREPARE_DATASETS:
            if name in compatible:
                item = compatible[name]
                print(
                    f"- {name}: train={item.training_tokens:,}, "
                    f"validation={item.validation_tokens:,}, directory={item.directory}"
                )
        """
    ),
]


model_cells = [
    markdown(
        """
        # 03 — GPT architecture, multi-dataset pretraining and fine-tuning

        The original decoder-only architecture (TokenEmbedding, RoPE, causal
        attention, SwiGLU, RMSNorm and Transformer blocks) is preserved in
        `src/model.py`. This notebook configures experiments without downloading
        source datasets or re-tokenizing text.
        """
    ),
    code(
        """
        from pathlib import Path

        # =============================
        # EXPERIMENT CONFIGURATION
        # =============================
        PREFERRED_TOKENIZER_PATH = Path("tokenizers/general_bpe_16k/tokenizer.json")
        LEGACY_TOKENIZER_PATH = Path("toy_llm_tokenizer/tokenizer.json")
        TOKENIZER_PATH = (
            PREFERRED_TOKENIZER_PATH
            if PREFERRED_TOKENIZER_PATH.is_file()
            else LEGACY_TOKENIZER_PATH
        )
        DATASET_ROOT = Path("datasets")

        # Specialized 2B-token continuation mixture. The three original prepared
        # datasets are reused; Notebook 02b supplies the three new datasets.
        TRAINING_DATASETS = [
            "tinystories",
            "wikipedia",
            "fineweb_edu",
            "cosmopedia_v2",
            "finemath",
            "stack_edu_python",
        ]
        DATASET_WEIGHTS = {
            "tinystories": 0.05,
            "wikipedia": 0.10,
            "fineweb_edu": 0.35,
            "cosmopedia_v2": 0.30,
            "finemath": 0.10,
            "stack_edu_python": 0.10,
        }
        EVALUATION_DATASETS = list(TRAINING_DATASETS)

        # Start from the completed base model without modifying its checkpoints.
        # Once this specialized run has a latest.pt, restarting the notebook
        # automatically resumes its complete model/optimizer/scaler state.
        RUN_NAME = "gpt500m_specialized_v1"
        BASE_FINAL_CHECKPOINT = Path("checkpoints/gpt500m_v1/final.pt")
        BASE_LATEST_CHECKPOINT = Path("checkpoints/gpt500m_v1/latest.pt")
        SPECIALIZED_LATEST_CHECKPOINT = Path("checkpoints") / RUN_NAME / "latest.pt"

        if SPECIALIZED_LATEST_CHECKPOINT.is_file():
            PRETRAINING_MODE = "scratch"
            INITIAL_CHECKPOINT = None
            RESUME_CHECKPOINT = SPECIALIZED_LATEST_CHECKPOINT
        else:
            PRETRAINING_MODE = "continue"
            INITIAL_CHECKPOINT = (
                BASE_FINAL_CHECKPOINT
                if BASE_FINAL_CHECKPOINT.is_file()
                else BASE_LATEST_CHECKPOINT if BASE_LATEST_CHECKPOINT.is_file() else None
            )
            RESUME_CHECKPOINT = None

        # Efficient 500M-class profile. With the 16K tokenizer this is about
        # 492.4M trainable parameters; the notebook prints the exact count.
        D_MODEL = 1280
        N_HEADS = 20
        N_LAYERS = 18
        D_FF = 5120
        MAX_SEQ_LEN = 1024
        DROPOUT = 0.0
        GRADIENT_CHECKPOINTING = True

        # Hardware-validated RTX 3090 profile: 32,768 tokens/optimizer step.
        # If 1,024 tokens does not fit alongside other GPU workloads, use
        # BLOCK_SIZE=512 and GRAD_ACCUM_STEPS=64 to preserve the same batch.
        BLOCK_SIZE = 1024
        BATCH_SIZE = 1
        GRAD_ACCUM_STEPS = 32
        LEARNING_RATE = 1e-4
        MIN_LEARNING_RATE = 1e-5
        WEIGHT_DECAY = 0.1
        GRAD_CLIP = 1.0
        WARMUP_STEPS = 500
        TARGET_TRAINING_TOKENS = 2_000_000_000
        TOKENS_PER_STEP = BLOCK_SIZE * BATCH_SIZE * GRAD_ACCUM_STEPS
        MAX_STEPS = (TARGET_TRAINING_TOKENS + TOKENS_PER_STEP - 1) // TOKENS_PER_STEP
        STEPS_THIS_RUN = 100
        LOG_INTERVAL = 10
        EVAL_INTERVAL = 100
        EVAL_BATCHES = 10
        CHECKPOINT_INTERVAL = 250
        RANDOM_SEED = 42

        # Explicit switches prevent accidental long-running work.
        RUN_TRAINING = False
        RUN_GENERATION = False
        RUN_SFT = False

        assert PRETRAINING_MODE in {"scratch", "continue"}
        if RESUME_CHECKPOINT and (PRETRAINING_MODE != "scratch" or INITIAL_CHECKPOINT):
            raise ValueError("Resume is separate from continued pretraining; choose one.")
        """
    ),
    code(
        """
        import math
        import time

        import numpy as np
        import torch
        from tqdm.auto import trange

        from src.checkpoint_utils import (
            load_for_continued_pretraining,
            resume_training,
            save_model_only,
            save_training_checkpoint,
        )
        from src.data_loader import MultiDatasetBatcher, discover_prepared_datasets
        from src.model import ModelConfig, build_model
        from src.tokenizer_utils import load_tokenizer

        torch.manual_seed(RANDOM_SEED)
        np.random.seed(RANDOM_SEED)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print("Device:", device)
        if torch.cuda.is_available():
            print("GPU:", torch.cuda.get_device_name(0))
        """
    ),
    code(
        """
        if not TOKENIZER_PATH.is_file():
            raise FileNotFoundError(
                "No trained tokenizer is available. Run 01_tokenizer.ipynb with "
                "TOKENIZER_MODE='train', then point TOKENIZER_PATH here to the "
                "saved tokenizer.json. Expected default scratch path: "
                f"{PREFERRED_TOKENIZER_PATH}"
            )
        tokenizer, tokenizer_metadata = load_tokenizer(TOKENIZER_PATH)
        TOKENIZER_FINGERPRINT = tokenizer_metadata["tokenizer_fingerprint"]
        VOCAB_SIZE = tokenizer.get_vocab_size()

        model_config = ModelConfig(
            vocab_size=VOCAB_SIZE,
            d_model=D_MODEL,
            n_heads=N_HEADS,
            n_layers=N_LAYERS,
            d_ff=D_FF,
            max_seq_len=MAX_SEQ_LEN,
            dropout=DROPOUT,
            gradient_checkpointing=GRADIENT_CHECKPOINTING,
        )
        model = build_model(model_config).to(device)
        print("Tokenizer fingerprint:", TOKENIZER_FINGERPRINT)
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        print(f"Tokens per optimizer step: {TOKENS_PER_STEP:,}")
        print(f"Optimizer steps for target: {MAX_STEPS:,}")
        """
    ),
    code(
        """
        # Lightweight architecture smoke test: forward, shifted loss and backward.
        smoke_x = torch.randint(0, VOCAB_SIZE, (2, 8), device=device)
        smoke_y = torch.randint(0, VOCAB_SIZE, (2, 8), device=device)
        model.zero_grad(set_to_none=True)
        smoke_logits, smoke_loss = model(smoke_x, targets=smoke_y)
        smoke_loss.backward()
        assert smoke_logits.shape == (2, 8, VOCAB_SIZE)
        assert torch.isfinite(smoke_loss)
        model.zero_grad(set_to_none=True)
        print("Architecture forward/backward smoke test passed.")
        """
    ),
    markdown("## Discover compatible prepared datasets"),
    code(
        """
        available_datasets = discover_prepared_datasets(
            DATASET_ROOT,
            TOKENIZER_FINGERPRINT,
            verify_hashes=False,
        )

        if available_datasets:
            print(f"Available datasets for {tokenizer_metadata['tokenizer_name']}:")
            for name, item in available_datasets.items():
                print(
                    f"- {name}: training={item.training_tokens:,}, "
                    f"validation={item.validation_tokens:,}"
                )
        else:
            print("No completed datasets match this tokenizer fingerprint.")

        missing_datasets = [
            name for name in TRAINING_DATASETS if name not in available_datasets
        ]
        if missing_datasets:
            print(
                "Missing selected datasets:", missing_datasets,
                "\\nPrepare them first in 02_prepare_data.ipynb. Nothing is prepared automatically."
            )

        selected_datasets = {
            name: available_datasets[name]
            for name in TRAINING_DATASETS
            if name in available_datasets
        }
        batcher = None
        if not missing_datasets and selected_datasets:
            batcher = MultiDatasetBatcher(
                selected_datasets,
                block_size=BLOCK_SIZE,
                batch_size=BATCH_SIZE,
                dataset_weights=DATASET_WEIGHTS,
                device=device,
                seed=RANDOM_SEED,
            )
            print("\\nTraining mixture:")
            for row in batcher.describe():
                print(row)

        missing_evaluation_datasets = [
            name for name in EVALUATION_DATASETS if name not in available_datasets
        ]
        if missing_evaluation_datasets:
            print("Unavailable evaluation datasets:", missing_evaluation_datasets)
        selected_evaluation_datasets = {
            name: available_datasets[name]
            for name in EVALUATION_DATASETS
            if name in available_datasets
        }
        evaluation_batcher = None
        if selected_evaluation_datasets:
            evaluation_batcher = MultiDatasetBatcher(
                selected_evaluation_datasets,
                block_size=BLOCK_SIZE,
                batch_size=BATCH_SIZE,
                device=device,
                seed=RANDOM_SEED,
            )

        def get_batch(split="train"):
            '''Keep the original training-loop interface across all mixtures.'''
            if batcher is None:
                raise RuntimeError(
                    "Selected prepared datasets are missing or incompatible. "
                    "Run 02_prepare_data.ipynb first."
                )
            return batcher.get_batch(split)
        """
    ),
    code(
        """
        if batcher is not None:
            test_x, test_y = get_batch("train")
            assert torch.equal(test_x[:, 1:], test_y[:, :-1])
            print("Batch shape:", tuple(test_x.shape))
            print("Sampled from:", batcher.last_dataset)
            print("One-token input/target shift verified.")
        """
    ),
    markdown("## Optimizer, fresh/continue/resume state, and training"),
    code(
        """
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LEARNING_RATE,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=WEIGHT_DECAY,
        )
        use_amp = device.type == "cuda"
        amp_dtype = (
            torch.bfloat16
            if use_amp and torch.cuda.is_bf16_supported()
            else torch.float16 if use_amp else torch.float32
        )
        use_grad_scaler = use_amp and amp_dtype == torch.float16

        # Deliberately retain the legacy-compatible API used by this project.
        scaler = torch.cuda.amp.GradScaler(enabled=use_grad_scaler)
        history = {"step": [], "train_loss": [], "dataset_validation": []}
        start_step = 0
        checkpoint_dir = Path("checkpoints") / RUN_NAME
        latest_checkpoint = checkpoint_dir / "latest.pt"
        final_checkpoint = checkpoint_dir / "final.pt"

        if RESUME_CHECKPOINT:
            restored = resume_training(
                RESUME_CHECKPOINT,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                expected_tokenizer_fingerprint=TOKENIZER_FINGERPRINT,
                expected_model_config=model_config.to_dict(),
                expected_training_datasets=TRAINING_DATASETS,
                expected_dataset_weights=DATASET_WEIGHTS,
                map_location=device,
            )
            start_step = int(restored["step"])
            history = restored["history"]
            print(f"Resumed the same run from step {start_step:,}.")
        elif PRETRAINING_MODE == "continue":
            if not INITIAL_CHECKPOINT:
                raise ValueError("INITIAL_CHECKPOINT is required for continue mode.")
            load_for_continued_pretraining(
                INITIAL_CHECKPOINT,
                model=model,
                expected_tokenizer_fingerprint=TOKENIZER_FINGERPRINT,
                expected_model_config=model_config.to_dict(),
                map_location=device,
            )
            print("Loaded compatible weights; optimizer/history start as a new run.")
        else:
            print("Starting from freshly initialized model weights.")

        def get_lr(step):
            if step < WARMUP_STEPS:
                return LEARNING_RATE * step / max(1, WARMUP_STEPS)
            if step >= MAX_STEPS:
                return MIN_LEARNING_RATE
            progress = (step - WARMUP_STEPS) / max(1, MAX_STEPS - WARMUP_STEPS)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return MIN_LEARNING_RATE + (LEARNING_RATE - MIN_LEARNING_RATE) * cosine
        """
    ),
    code(
        """
        @torch.no_grad()
        def evaluate_datasets(dataset_names=None, eval_batches=EVAL_BATCHES):
            '''Return comparable fixed-sample validation loss/perplexity per dataset.'''
            if evaluation_batcher is None:
                raise RuntimeError("No compatible prepared datasets are loaded.")
            names = dataset_names or EVALUATION_DATASETS
            results = {}
            model.eval()
            for dataset_name in names:
                if dataset_name not in selected_evaluation_datasets:
                    print(f"Skipping unavailable evaluation dataset: {dataset_name}")
                    continue
                losses = []
                for batch_index in range(eval_batches):
                    x, y = evaluation_batcher.get_fixed_validation_batch(
                        dataset_name, batch_index
                    )
                    with torch.autocast(
                        device_type=device.type,
                        dtype=amp_dtype,
                        enabled=use_amp,
                    ):
                        _, loss = model(x, targets=y)
                    losses.append(loss.item())
                mean_loss = float(np.mean(losses))
                results[dataset_name] = {
                    "loss": mean_loss,
                    "perplexity": math.exp(mean_loss),
                }
            model.train()
            return results

        if evaluation_batcher is not None:
            baseline_evaluation = evaluate_datasets(eval_batches=min(2, EVAL_BATCHES))
            print("Initial per-dataset validation:", baseline_evaluation)
        """
    ),
    code(
        """
        if not RUN_TRAINING:
            print("Training is disabled. Set RUN_TRAINING=True when ready.")
        elif batcher is None:
            raise RuntimeError("Cannot train until all selected datasets are prepared.")
        else:
            model.train()
            end_step = min(start_step + STEPS_THIS_RUN, MAX_STEPS)
            started = time.perf_counter()
            for step in trange(start_step + 1, end_step + 1, desc="Pretraining"):
                lr = get_lr(step)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                accumulated_loss = 0.0
                for _ in range(GRAD_ACCUM_STEPS):
                    x, y = get_batch("train")
                    with torch.autocast(
                        device_type=device.type,
                        dtype=amp_dtype,
                        enabled=use_amp,
                    ):
                        _, loss = model(x, targets=y)
                        scaled_loss = loss / GRAD_ACCUM_STEPS
                    scaler.scale(scaled_loss).backward()
                    accumulated_loss += loss.detach().item()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()
                average_loss = accumulated_loss / GRAD_ACCUM_STEPS

                if step % LOG_INTERVAL == 0 or step == end_step:
                    print(
                        f"Step {step:,}/{MAX_STEPS:,} | loss={average_loss:.4f} "
                        f"| lr={lr:.6g} | elapsed={time.perf_counter()-started:.1f}s"
                    )
                if step % EVAL_INTERVAL == 0 or step == end_step:
                    evaluation = evaluate_datasets()
                    history["step"].append(step)
                    history["train_loss"].append(average_loss)
                    history["dataset_validation"].append(evaluation)
                    print("Per-dataset validation:", evaluation)
                if step % CHECKPOINT_INTERVAL == 0 or step == end_step:
                    save_training_checkpoint(
                        latest_checkpoint,
                        model=model,
                        optimizer=optimizer,
                        scaler=scaler,
                        step=step,
                        history=history,
                        model_config=model_config.to_dict(),
                        tokenizer_fingerprint=TOKENIZER_FINGERPRINT,
                        training_datasets=TRAINING_DATASETS,
                        dataset_weights=DATASET_WEIGHTS,
                    )
                    print("Saved:", latest_checkpoint)

            if end_step >= MAX_STEPS:
                save_model_only(
                    final_checkpoint,
                    model=model,
                    model_config=model_config.to_dict(),
                    tokenizer_fingerprint=TOKENIZER_FINGERPRINT,
                    training_datasets=TRAINING_DATASETS,
                    dataset_weights=DATASET_WEIGHTS,
                )
                print("Saved final model-only artifact:", final_checkpoint)
        """
    ),
    markdown("## Text generation"),
    code(
        """
        @torch.no_grad()
        def generate_text(model, tokenizer, prompt, max_new_tokens=100, temperature=0.8, top_k=40):
            if temperature <= 0:
                raise ValueError("temperature must be positive.")
            model.eval()
            token_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
            if not token_ids:
                raise ValueError("Prompt must contain at least one token.")
            tokens = torch.tensor([token_ids], dtype=torch.long, device=device)
            eos_id = tokenizer.token_to_id("[EOS]")
            for _ in range(max_new_tokens):
                logits, _ = model(tokens[:, -model.max_seq_len:])
                next_logits = logits[:, -1, :].float() / temperature
                if top_k is not None:
                    threshold = torch.topk(
                        next_logits, min(top_k, next_logits.size(-1))
                    ).values[:, -1:]
                    next_logits = next_logits.masked_fill(
                        next_logits < threshold, float("-inf")
                    )
                next_id = torch.multinomial(torch.softmax(next_logits, dim=-1), 1)
                if eos_id is not None and next_id.item() == eos_id:
                    break
                tokens = torch.cat((tokens, next_id), dim=1)
            return tokenizer.decode(tokens[0].tolist(), skip_special_tokens=True)

        if RUN_GENERATION:
            for prompt in ["Once upon a time", "A scientist discovered"]:
                print(generate_text(model, tokenizer, prompt))
        """
    ),
    markdown(
        """
        ## Optional mixed supervised fine-tuning

        The default mixture combines Dolly 15K with UltraChat 200K. It samples
        examples lazily, masks prompt tokens from loss, and saves SFT separately
        under the experiment directory. No SFT data is downloaded unless
        `RUN_SFT=True`.
        """
    ),
    code(
        """
        SFT_DATASETS = ["databricks_dolly_15k", "ultrachat_200k"]
        SFT_DATASET_WEIGHTS = {
            "databricks_dolly_15k": 0.2,
            "ultrachat_200k": 0.8,
        }
        SFT_SEQ_LEN = min(1024, MAX_SEQ_LEN)
        SFT_BATCH_SIZE = 1
        SFT_GRAD_ACCUM = 32
        SFT_LEARNING_RATE = 2e-5
        SFT_TOTAL_STEPS = 10_000
        SFT_STEPS_THIS_RUN = 100
        SFT_EVAL_INTERVAL = 100
        SFT_EVAL_BATCHES = 20
        SFT_CHECKPOINT_INTERVAL = 250
        SFT_RESUME_CHECKPOINT = None

        def format_sft_prompt(instruction, context=""):
            prompt = f"### Instruction:\\n{instruction.strip()}\\n\\n"
            if (context or "").strip():
                prompt += f"### Context:\\n{context.strip()}\\n\\n"
            return prompt + "### Response:\\n"

        def dolly_messages(example):
            instruction = (example.get("instruction") or "").strip()
            context = (example.get("context") or "").strip()
            response = (example.get("response") or "").strip()
            if context:
                instruction += f"\\n\\n### Context:\\n{context}"
            return [
                {"role": "user", "content": instruction},
                {"role": "assistant", "content": response},
            ]

        def ultrachat_messages(example):
            '''Use the first complete user/assistant exchange from a conversation.'''
            selected = []
            for message in example.get("messages", []):
                role = message.get("role")
                content = (message.get("content") or "").strip()
                if not content:
                    continue
                if role == "system" and not selected:
                    selected.append({"role": "system", "content": content})
                elif role == "user" and not any(m["role"] == "user" for m in selected):
                    selected.append({"role": "user", "content": content})
                elif role == "assistant" and any(m["role"] == "user" for m in selected):
                    selected.append({"role": "assistant", "content": content})
                    break
            return selected

        def encode_sft_messages(messages):
            token_ids = []
            supervised = []
            eos_id = tokenizer.token_to_id("[EOS]")

            def append_text(text, train_on_text=False):
                ids = tokenizer.encode(text, add_special_tokens=False).ids
                token_ids.extend(ids)
                supervised.extend([train_on_text] * len(ids))

            for message in messages:
                role = message.get("role")
                content = (message.get("content") or "").strip()
                if not content:
                    continue
                if role == "system":
                    append_text(f"### System:\\n{content}\\n\\n")
                elif role == "user":
                    append_text(f"### Instruction:\\n{content}\\n\\n")
                elif role == "assistant":
                    append_text("### Response:\\n")
                    append_text(content, train_on_text=True)
                    token_ids.append(eos_id)
                    supervised.append(True)

            if len(token_ids) < 2 or len(token_ids) - 1 > SFT_SEQ_LEN:
                return None
            labels = [
                token_id if is_supervised else -100
                for token_id, is_supervised in zip(token_ids[1:], supervised[1:])
            ]
            if all(label == -100 for label in labels):
                return None
            return {"input_ids": token_ids[:-1], "labels": labels}
        """
    ),
    code(
        """
        if not RUN_SFT:
            print("Mixed fine-tuning is disabled. Set RUN_SFT=True when ready.")
        else:
            from datasets import load_dataset

            dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
            dolly_splits = dolly.train_test_split(test_size=0.05, seed=RANDOM_SEED)
            sft_sources = {
                "databricks_dolly_15k": {
                    "train": dolly_splits["train"],
                    "validation": dolly_splits["test"],
                    "adapter": dolly_messages,
                },
                "ultrachat_200k": {
                    "train": load_dataset(
                        "HuggingFaceH4/ultrachat_200k", split="train_sft"
                    ),
                    "validation": load_dataset(
                        "HuggingFaceH4/ultrachat_200k", split="test_sft"
                    ),
                    "adapter": ultrachat_messages,
                },
            }
            selected_sft_sources = {
                name: sft_sources[name] for name in SFT_DATASETS
            }
            weight_total = sum(SFT_DATASET_WEIGHTS[name] for name in SFT_DATASETS)
            sft_probabilities = np.array(
                [SFT_DATASET_WEIGHTS[name] / weight_total for name in SFT_DATASETS]
            )
            print("SFT rows:")
            for name, source in selected_sft_sources.items():
                print(
                    f"- {name}: train={len(source['train']):,}, "
                    f"validation={len(source['validation']):,}, "
                    f"weight={SFT_DATASET_WEIGHTS[name]:.2f}"
                )

            pad_id = tokenizer.token_to_id("[PAD]")
            sft_rng = np.random.default_rng(RANDOM_SEED)
            sft_eval_rng = np.random.default_rng(RANDOM_SEED + 1)

            def get_sft_batch(split="train"):
                rng = sft_rng if split == "train" else sft_eval_rng
                examples = []
                attempts = 0
                while len(examples) < SFT_BATCH_SIZE:
                    attempts += 1
                    if attempts > 1_000:
                        raise RuntimeError(
                            "Could not sample enough SFT examples within SFT_SEQ_LEN."
                        )
                    dataset_name = rng.choice(SFT_DATASETS, p=sft_probabilities)
                    source = selected_sft_sources[dataset_name]
                    data = source[split]
                    raw = data[int(rng.integers(0, len(data)))]
                    encoded = encode_sft_messages(source["adapter"](raw))
                    if encoded is not None:
                        examples.append(encoded)
                length = max(len(item["input_ids"]) for item in examples)
                x = torch.full((SFT_BATCH_SIZE, length), pad_id, dtype=torch.long)
                y = torch.full((SFT_BATCH_SIZE, length), -100, dtype=torch.long)
                for index, item in enumerate(examples):
                    size = len(item["input_ids"])
                    x[index, :size] = torch.tensor(item["input_ids"])
                    y[index, :size] = torch.tensor(item["labels"])
                return x.to(device), y.to(device)

            # Pretraining and SFT use separate optimizers. Release a restored
            # pretraining optimizer state before allocating SFT Adam moments.
            if "optimizer" in globals():
                del optimizer
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            sft_optimizer = torch.optim.AdamW(
                model.parameters(), lr=SFT_LEARNING_RATE, weight_decay=0.01
            )
            sft_scaler = torch.cuda.amp.GradScaler(enabled=use_grad_scaler)
            sft_history = {"step": [], "train_loss": [], "validation_loss": []}
            sft_start = 0
            sft_path = checkpoint_dir / "sft_latest.pt"
            if SFT_RESUME_CHECKPOINT:
                restored = resume_training(
                    SFT_RESUME_CHECKPOINT,
                    model=model,
                    optimizer=sft_optimizer,
                    scaler=sft_scaler,
                    expected_tokenizer_fingerprint=TOKENIZER_FINGERPRINT,
                    expected_model_config=model_config.to_dict(),
                    expected_training_datasets=SFT_DATASETS,
                    expected_dataset_weights=SFT_DATASET_WEIGHTS,
                    map_location=device,
                )
                sft_start = int(restored["step"])
                sft_history = restored["history"]

            @torch.no_grad()
            def evaluate_sft(eval_batches=SFT_EVAL_BATCHES):
                model.eval()
                losses = []
                for _ in range(eval_batches):
                    x, y = get_sft_batch("validation")
                    with torch.autocast(
                        device_type=device.type, dtype=amp_dtype, enabled=use_amp
                    ):
                        _, loss = model(x, targets=y)
                    losses.append(loss.item())
                model.train()
                return float(np.mean(losses))

            model.train()
            sft_end = min(sft_start + SFT_STEPS_THIS_RUN, SFT_TOTAL_STEPS)
            for step in trange(sft_start + 1, sft_end + 1, desc="Mixed SFT"):
                sft_optimizer.zero_grad(set_to_none=True)
                running = 0.0
                for _ in range(SFT_GRAD_ACCUM):
                    x, y = get_sft_batch("train")
                    with torch.autocast(
                        device_type=device.type, dtype=amp_dtype, enabled=use_amp
                    ):
                        _, loss = model(x, targets=y)
                    sft_scaler.scale(loss / SFT_GRAD_ACCUM).backward()
                    running += loss.item()
                sft_scaler.unscale_(sft_optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                sft_scaler.step(sft_optimizer)
                sft_scaler.update()
                if step % SFT_EVAL_INTERVAL == 0 or step == sft_end:
                    val_loss = evaluate_sft()
                    sft_history["step"].append(step)
                    sft_history["train_loss"].append(running / SFT_GRAD_ACCUM)
                    sft_history["validation_loss"].append(val_loss)
                    print(f"SFT {step}: train={running/SFT_GRAD_ACCUM:.4f}, val={val_loss:.4f}")
                if step % SFT_CHECKPOINT_INTERVAL == 0 or step == sft_end:
                    save_training_checkpoint(
                        sft_path,
                        model=model,
                        optimizer=sft_optimizer,
                        scaler=sft_scaler,
                        step=step,
                        history=sft_history,
                        model_config=model_config.to_dict(),
                        tokenizer_fingerprint=TOKENIZER_FINGERPRINT,
                        training_datasets=SFT_DATASETS,
                        dataset_weights=SFT_DATASET_WEIGHTS,
                        extra={"stage": "supervised_fine_tuning"},
                    )
        """
    ),
    code(
        """
        @torch.no_grad()
        def generate_sft_response(
            instruction,
            context="",
            max_new_tokens=100,
            temperature=0.7,
            top_k=40,
        ):
            prompt = format_sft_prompt(instruction, context)
            full_text = generate_text(
                model,
                tokenizer,
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
            )
            answer = full_text[len(prompt):] if full_text.startswith(prompt) else full_text
            for delimiter in ("### Instruction:", "### Context:", "### Response:"):
                answer = answer.split(delimiter)[0]
            return answer.strip()
        """
    ),
]


write_notebook("01_tokenizer.ipynb", tokenizer_cells)
write_notebook("02_prepare_data.ipynb", preparation_cells)
write_notebook("02_prepare_data2.ipynb", preparation2_cells)
write_notebook("03_model_architecture.ipynb", model_cells)
write_notebook(
    "04_pretraining.ipynb",
    [
        markdown(
            """
            # Pretraining workflow moved to Notebook 03

            Open `03_model_architecture.ipynb` for tokenizer-compatible prepared-data
            discovery, multi-dataset sampling, scratch/continue/resume modes,
            per-dataset evaluation, generation, and Dolly fine-tuning. This notebook
            remains as a compatibility pointer and performs no automatic work.
            """
        )
    ],
)

print("Notebook front ends rebuilt.")
