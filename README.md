# Toy LLM Lab

A notebook-first, reusable GPT experiment pipeline. Tokenizer training, dataset
preparation, and model training are independent workflows connected by an exact
SHA-256 tokenizer fingerprint.

## Workflow

1. **`01_tokenizer.ipynb`** — load the preserved legacy tokenizer or train a
   versioned byte-level BPE tokenizer from one or more streaming datasets.
2. **`02_prepare_data.ipynb`** — select any saved tokenizer and incrementally
   prepare one or more datasets as tokenizer-specific `uint32` binaries.
3. **`02_prepare_data2.ipynb`** — reuse `general_bpe_16k` to prepare only the
   specialized continuation sources: Cosmopedia v2, FineMath-4plus, and
   Stack-Edu Python. Existing 10B-token binaries are not reprocessed.
4. **`03_model_architecture.ipynb`** — discover only compatible completed
   datasets, train from scratch or continue compatible weights, resume an exact
   interrupted run, evaluate each dataset, generate text, and optionally run
   mixed Dolly/UltraChat supervised fine-tuning.
5. **`03_model_architecture2.ipynb`** — make one exhaustive pass over every
   prepared training token with per-dataset cursors, exact sampler-state resume,
   an overall progress report, and an explicitly confirmed progress-reset cell.

The notebooks keep editable configuration and experiments near the top. Shared
implementation is in `src/` and is covered by lightweight tests.

## GPU setup

`requirements.txt` intentionally does not install PyTorch. A generic `pip`
install can select a CPU-only PyTorch wheel and replace a working CUDA build.
For the `minigptv` notebook kernel and an NVIDIA GPU, install the matching trio
from the official CUDA wheel index in a notebook cell:

```python
%pip install --force-reinstall --no-cache-dir torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

Restart the notebook kernel after installation, then verify it before training:

```python
import sys
import torch

print(sys.executable)
print("PyTorch:", torch.__version__)
print("CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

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

The checked-in 500M-class profile targets 10B pretraining tokens: 480M
TinyStories, 2B Wikipedia, and 7.52B FineWeb-Edu. TinyStories is capped just
below the approximately 485.3M training and 4.88M validation tokens observed
when its complete official splits are processed with this tokenizer. The `uint32` training binaries
need about 40 GB before validation files and caches. Preparation is disabled by
default and atomically replaces the smaller compatible binaries only after the
new outputs have been completed and validated.

For the optional continuation corpus, `02_prepare_data2.ipynb` prepares 1B
Cosmopedia v2 tokens, 500M FineMath-4plus tokens, and 500M Stack-Edu Python
tokens under separate dataset directories. Stack-Edu's published Parquet files
contain Software Heritage blob IDs instead of source text, so its adapter uses
bounded concurrent requests to hydrate code from the public Software Heritage
S3 bucket. Install the updated requirements (including `boto3`) before enabling
that notebook. Its preparation switch is disabled by default.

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

Notebook 03 now defaults to a separate 2B-token specialized continuation run
named `gpt500m_specialized_v1`. It mixes the three original datasets with
Cosmopedia v2, FineMath-4plus, and Stack-Edu Python. On its first run it loads
`gpt500m_v1/final.pt` (falling back to `latest.pt`); after it has written its
own `latest.pt`, reopening the notebook automatically performs an exact resume
of the specialized optimizer, scaler, history, and step. The original
`gpt500m_v1` checkpoints are never overwritten.

The default model profile is the practical 500M class for a 16K vocabulary:
18 layers, width 1280, 20 attention heads, and SwiGLU width 5120 (about 492.4M
trainable parameters). It starts conservatively on a 24 GB RTX 3090 with a
1024-token block, micro-batch size 1, accumulation over 32 micro-batches,
BF16/FP16 autocast, and activation checkpointing. Ten billion sampled tokens
are 305,176 optimizer steps at that effective batch size. `RUN_TRAINING=False`
and `STEPS_THIS_RUN` keep long runs explicit and resumable.
If the initial 1024-token configuration runs out of memory, use
`BLOCK_SIZE=512` and `GRAD_ACCUM_STEPS=64` to retain the same 32,768-token
effective batch.

For guaranteed one-pass corpus coverage, use `03_model_architecture2.ipynb`.
It reads non-overlapping windows from all six prepared datasets without
replacement and saves each dataset cursor plus the sampler RNG in
`checkpoints/gpt500m_all_tokens_v1/latest.pt`. Its progress bar and
`progress.json` report progress across the complete corpus even when work is
split across notebook sessions. Rerunning the training cell continues in the
same kernel; reopening the notebook resumes the last atomic checkpoint. A
keyboard interrupt saves a consistent state, while a forced process shutdown
may replay at most the work since the last periodic checkpoint. The reset cell
requires both its enable switch and the displayed run-specific confirmation
phrase; it does not remove prepared datasets or source checkpoints.

### Fine-tune with the larger instruction mixture

The optional SFT section lazily samples Dolly 15K and UltraChat 200K at 20/80
weights instead of materializing the full encoded corpus in memory. Defaults
use a 1024-token sequence, batch size 1, gradient accumulation of 32, a `2e-5`
learning rate, 20-batch validation, and separate resumable SFT checkpoints.
Set `RUN_SFT=True` only after loading a completed compatible pretraining
checkpoint; the datasets are not downloaded otherwise.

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
