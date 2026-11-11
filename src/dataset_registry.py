"""Dataset definitions shared by tokenizer and preparation workflows.

Only this module knows Hugging Face dataset paths and schemas.  Adding a new
dataset normally means registering one :class:`DatasetSpec`; the tokenizer and
preparation code do not need to change.
"""

from __future__ import annotations

import gzip
import io
import os
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any, Callable, Iterable, Iterator, Mapping, MutableMapping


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
    content_hydrator: str | None = None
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
    "cosmopedia_v2": DatasetSpec(
        name="cosmopedia_v2",
        display_name="Cosmopedia v2",
        path="HuggingFaceTB/smollm-corpus",
        config="cosmopedia-v2",
        text_field="text",
        train_split="train",
        validation_split=None,
        description="Synthetic textbooks, educational articles and stories.",
    ),
    "finemath": DatasetSpec(
        name="finemath",
        display_name="FineMath 4+",
        path="HuggingFaceTB/finemath",
        config="finemath-4plus",
        text_field="text",
        id_field="url",
        train_split="train",
        validation_split=None,
        description="Highest-quality FineMath subset with worked mathematical content.",
    ),
    "stack_edu_python": DatasetSpec(
        name="stack_edu_python",
        display_name="Stack-Edu Python",
        path="HuggingFaceTB/stack-edu",
        config="Python",
        text_field="text",
        id_field="blob_id",
        train_split="train",
        validation_split=None,
        content_hydrator="software_heritage_s3_gzip",
        description=(
            "Educationally filtered Python whose text is hydrated from the "
            "public Software Heritage S3 bucket."
        ),
    ),
}


def _hydrate_records_bounded(
    records: Iterable[Mapping[str, Any]],
    fetch_text: Callable[[Mapping[str, Any]], str],
    *,
    max_workers: int,
    prefetch: int,
) -> Iterator[Mapping[str, Any]]:
    """Hydrate streaming records concurrently while preserving source order."""

    if max_workers <= 0 or prefetch <= 0:
        raise ValueError("Hydration worker and prefetch counts must be positive.")
    iterator = iter(records)
    pending: deque[tuple[Mapping[str, Any], Future[str]]] = deque()
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        while True:
            while len(pending) < prefetch:
                try:
                    record = next(iterator)
                except StopIteration:
                    break
                pending.append((record, executor.submit(fetch_text, record)))
            if not pending:
                break
            record, future = pending.popleft()
            hydrated = dict(record)
            hydrated["text"] = future.result()
            yield hydrated


def _hydrate_software_heritage_records(
    records: Iterable[Mapping[str, Any]],
) -> Iterator[Mapping[str, Any]]:
    """Resolve Stack-Edu blob IDs from Software Heritage's public S3 bucket."""

    try:
        import boto3
        from botocore import UNSIGNED
        from botocore.config import Config
        from botocore.exceptions import ClientError
    except ImportError as exc:  # pragma: no cover - notebook dependency
        raise ImportError(
            "Stack-Edu hydration requires boto3 and botocore. Run: pip install boto3"
        ) from exc

    workers = int(os.environ.get("STACK_EDU_FETCH_WORKERS", "16"))
    prefetch = int(os.environ.get("STACK_EDU_FETCH_PREFETCH", str(workers * 4)))
    client = boto3.client(
        "s3",
        region_name="us-east-1",
        config=Config(signature_version=UNSIGNED, max_pool_connections=workers),
    )

    def fetch_text(record: Mapping[str, Any]) -> str:
        blob_id = str(record.get("blob_id") or "")
        if not blob_id:
            return ""
        try:
            response = client.get_object(
                Bucket="softwareheritage",
                Key=f"content/{blob_id}",
            )
        except ClientError as exc:
            error_code = exc.response.get("Error", {}).get("Code")
            if error_code in {"NoSuchKey", "404"}:
                return ""
            raise
        body = response["Body"]
        try:
            compressed = body.read()
        finally:
            body.close()
        with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as stream:
            return stream.read().decode("utf-8", errors="ignore")

    return _hydrate_records_bounded(
        records,
        fetch_text,
        max_workers=workers,
        prefetch=prefetch,
    )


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
    if spec.content_hydrator == "software_heritage_s3_gzip":
        return _hydrate_software_heritage_records(dataset)
    if spec.content_hydrator:
        raise ValueError(
            f"Unsupported content hydrator for {dataset_name}: {spec.content_hydrator}"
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
