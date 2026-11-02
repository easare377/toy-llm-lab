# Toy LLM Lab

A notebook-first, reusable GPT experiment pipeline. Tokenizer training, dataset
preparation, and model training are independent workflows connected by an exact
SHA-256 tokenizer fingerprint.

## Workflow

1. **`01_tokenizer.ipynb`** — load the preserved legacy tokenizer or train a
   versioned byte-level BPE tokenizer from one or more streaming datasets.
2. **`02_prepare_data.ipynb`** — select any saved tokenizer and incrementally
   prepare one or more datasets as tokenizer-specific `uint32` binaries.
3. **`03_model_architecture.ipynb`** — discover only compatible completed
   datasets, train from scratch or continue compatible weights, resume an exact
   interrupted run, evaluate each dataset, generate text, and optionally run
   Dolly supervised fine-tuning.

The notebooks keep editable configuration and experiments near the top. Shared
implementation is in `src/` and is covered by lightweight tests.

## Artifact layout

```text
tokenizers/<tokenizer-name>/
  tokenizer.json
  metadata.json

datasets/<dataset-name>/<tokenizer-name>/
  train.bin
  validation.bin
  metadata.json

checkpoints/<run-name>/
  latest.pt
  final.pt
```

Directory names are for humans. `metadata.json` fingerprints are the authority:
matching vocabulary sizes are **not** proof that token IDs have the same meaning.

The existing `toy_llm_tokenizer/`, `toy_llm_data/`, and top-level legacy
checkpoint files are not moved, overwritten, or deleted automatically.

## Dataset registry

`src/dataset_registry.py` defines:

- `tinystories` → `roneneldan/TinyStories`, official `train` and `validation`,
  text field `text`.
- `wikipedia` → `wikimedia/wikipedia`, config `20231101.en`, one `train` split,
  fields `id`, `url`, `title`, `text`.
- `fineweb_edu` → `HuggingFaceFW/fineweb-edu`, config `sample-10BT`, one `train`
  split, text field `text`.

For single-split sources, preprocessing assigns whole documents to validation
with a deterministic SHA-256 rule. Adding a dataset requires one `DatasetSpec`.

## Common operations

### Train a mixed tokenizer

In `01_tokenizer.ipynb`, set:

```python
TOKENIZER_MODE = "train"
TOKENIZER_DATASETS = ["tinystories", "wikipedia", "fineweb_edu"]
TOKENIZER_DATASET_WEIGHTS = {
    "tinystories": 0.2,
    "wikipedia": 0.4,
    "fineweb_edu": 0.4,
}
```

Weights represent accepted **document proportions**, not token proportions. A
seeded streaming sampler attempts exact document quotas up to
`MAX_TRAINING_DOCUMENTS` without materializing source corpora.

### Prepare data without retraining

In `02_prepare_data.ipynb`, point `TOKENIZER_PATH` at any saved
`tokenizer.json`, choose `PREPARE_DATASETS`, set token targets, and enable
`RUN_PREPARATION`. Compatible completed outputs are skipped when
`SKIP_EXISTING=True`; incompatible outputs fail clearly.

### Train, continue, or resume

In `03_model_architecture.ipynb`:

- `PRETRAINING_MODE = "scratch"` initializes new model weights.
- `PRETRAINING_MODE = "continue"` plus `INITIAL_CHECKPOINT` loads compatible
  model weights but starts a new optimizer and experiment history.
- `RESUME_CHECKPOINT` restores the model, optimizer, scaler, step, history,
  mixture, and random states for the same interrupted run.

`TRAINING_DATASETS` and `DATASET_WEIGHTS` select the memmapped mixture. Each
batch comes from one selected dataset, preserving the existing `x, y =
get_batch("train")` training-loop interface.

### Safe cleanup

The manual cleanup cell is disabled by default. It always builds and saves a
dry-run report first. Deletion additionally requires:

```python
DRY_RUN = False
CONFIRM_RESET = "DELETE PROJECT ARTIFACTS"
```

Targets are resolved under project-owned `tokenizers/`, `datasets/`,
`checkpoints/`, `outputs/`, `toy_llm_tokenizer/`, or `toy_llm_data/` only.
Source notebooks, the project root, and the global Hugging Face cache are
rejected or outside scope.

For a completely fresh rerun of every notebook, use:

```python
RESET_EVERYTHING = True
DRY_RUN = True
CONFIRM_RESET = ""
```

Inspect the saved plan first. Then change only the last two values to
`DRY_RUN = False` and `CONFIRM_RESET = "DELETE PROJECT ARTIFACTS"`. A full
reset removes the legacy tokenizer/data, all versioned tokenizers and prepared
datasets, all checkpoints, and experiment outputs. It never deletes notebooks,
`src/`, tests, configuration files, or the repository itself.

## Tests

Tests use tiny in-memory text sources and temporary files—no large downloads or
training runs:

```powershell
python -m pytest -q
```

They cover tokenizer loading/training/fingerprints, independent data
preparation, skip and compatibility behavior, memmaps and weighted batches,
input/target shifting, model forward/backward, compatible and incompatible
checkpoints, exact resume, and cleanup safety.
