"""Dataset definitions shared by tokenizer and preparation workflows.

Only this module knows Hugging Face dataset paths and schemas.  Adding a new
dataset normally means registering one :class:`DatasetSpec`; the tokenizer and
preparation code do not need to change.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping, MutableMapping


@dataclass(frozen=True)
class DatasetSpec:
    """Describe a text dataset without downloading it.

    ``validation_split`` is ``None`` when Hugging Face only publishes a train
    split.  In that case data preparation creates a deterministic document-
    level split; it never slices a token stream after tokenization.
    """

    name: str
    display_name: str
    path: str
    config: str | None
    text_field: str
    train_split: str = "train"
    validation_split: str | None = None
    title_field: str | None = None
    id_field: str | None = None
    revision: str | None = None
    description: str = ""

    def extract_text(
        self,
        record: Mapping[str, Any],
        *,
        include_title: bool = False,
    ) -> str:
        """Extract normalized document text from one source record."""

        value = record.get(self.text_field, "")
        text = value if isinstance(value, str) else str(value or "")
        text = text.strip()

        if include_title and self.title_field:
            value = record.get(self.title_field, "")
            title = value if isinstance(value, str) else str(value or "")
            title = title.strip()
            if title and text:
                text = f"{title}\n\n{text}"
            elif title:
                text = title
        return text

    def document_id(self, record: Mapping[str, Any]) -> str | None:
        """Return a stable source ID when the dataset publishes one."""

        if not self.id_field:
            return None
        value = record.get(self.id_field)
        return None if value is None else str(value)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable registry description."""

        return asdict(self)


DATASET_REGISTRY: MutableMapping[str, DatasetSpec] = {
    "tinystories": DatasetSpec(
        name="tinystories",
        display_name="TinyStories",
        path="roneneldan/TinyStories",
        config=None,
        text_field="text",
        train_split="train",
        validation_split="validation",
        description="Synthetic short stories with official train/validation splits.",
    ),
    "wikipedia": DatasetSpec(
        name="wikipedia",
        display_name="English Wikipedia (2023-11-01)",
        path="wikimedia/wikipedia",
        config="20231101.en",
        text_field="text",
        title_field="title",
        id_field="id",
        train_split="train",
        validation_split=None,
        description="Cleaned full English Wikipedia articles; train split only.",
    ),
    "fineweb_edu": DatasetSpec(
        name="fineweb_edu",
        display_name="FineWeb-Edu sample-10BT",
        path="HuggingFaceFW/fineweb-edu",
        config="sample-10BT",
        text_field="text",
        id_field="id",
        train_split="train",
        validation_split=None,
        description="Educational web-text sample; train split only.",
    ),
}


def register_dataset(spec: DatasetSpec, *, replace: bool = False) -> None:
    """Register an additional dataset adapter.

    Args:
        spec: Dataset schema and Hugging Face location.
        replace: Permit replacing an existing registry key.
    """

    if spec.name in DATASET_REGISTRY and not replace:
        raise KeyError(f"Dataset {spec.name!r} is already registered.")
    DATASET_REGISTRY[spec.name] = spec


def get_dataset_spec(name: str) -> DatasetSpec:
    """Look up a dataset by its short registry name."""

    try:
        return DATASET_REGISTRY[name]
    except KeyError as exc:
        choices = ", ".join(sorted(DATASET_REGISTRY))
        raise KeyError(f"Unknown dataset {name!r}. Available: {choices}") from exc


def describe_registry() -> list[dict[str, Any]]:
    """Return registry entries for a notebook-friendly table."""

    return [DATASET_REGISTRY[name].to_dict() for name in sorted(DATASET_REGISTRY)]


def load_huggingface_split(
    dataset_name: str,
    split: str,
    *,
    streaming: bool = True,
    revision: str | None = None,
    shuffle_seed: int | None = None,
    shuffle_buffer_size: int = 10_000,
) -> Iterable[Mapping[str, Any]]:
    """Load one registered split lazily.

    ``datasets`` is imported only here so lightweight tests and local artifact
    validation do not require the Hugging Face package or network access.
    """

    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - depends on notebook env
        raise ImportError(
            "Install the optional 'datasets' package before streaming Hugging "
            "Face sources: pip install datasets"
        ) from exc

    spec = get_dataset_spec(dataset_name)
    selected_revision = revision if revision is not None else spec.revision
    kwargs: dict[str, Any] = {
        "split": split,
        "streaming": streaming,
    }
    if selected_revision:
        kwargs["revision"] = selected_revision

    dataset = load_dataset(spec.path, spec.config, **kwargs)
    if shuffle_seed is not None:
        if not streaming:
            dataset = dataset.shuffle(seed=shuffle_seed)
        else:
            dataset = dataset.shuffle(
                seed=shuffle_seed,
                buffer_size=shuffle_buffer_size,
            )
    return dataset


def iter_dataset_texts(
    dataset_name: str,
    *,
    split: str | None = None,
    include_title: bool = False,
    streaming: bool = True,
    revision: str | None = None,
    shuffle_seed: int | None = None,
) -> Iterable[str]:
    """Yield non-empty text documents from a registered dataset."""

    spec = get_dataset_spec(dataset_name)
    selected_split = split or spec.train_split
    records = load_huggingface_split(
        dataset_name,
        selected_split,
        streaming=streaming,
        revision=revision,
        shuffle_seed=shuffle_seed,
    )
    for record in records:
        text = spec.extract_text(record, include_title=include_title)
        if text:
            yield text
