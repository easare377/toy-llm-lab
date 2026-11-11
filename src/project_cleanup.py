"""Explicit, dry-run-first cleanup for project-owned generated artifacts."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping

CONFIRMATION_PHRASE = "DELETE PROJECT ARTIFACTS"

ARTIFACT_DIRECTORIES = {
    "legacy_tokenizer": "toy_llm_tokenizer",
    "legacy_data": "toy_llm_data",
    "tokenizers": "tokenizers",
    "prepared_data": "datasets",
    "prepared_sft_data": "datasets_sft",
    "checkpoints": "checkpoints",
    "training_outputs": "outputs",
}


class UnsafeCleanupTarget(ValueError):
    """Raised when a cleanup target escapes its allowed artifact directory."""


@dataclass(frozen=True)
class CleanupEntry:
    category: str
    path: str
    exists: bool
    kind: str


@dataclass(frozen=True)
class CleanupPlan:
    project_root: str
    created_at: str
    entries: tuple[CleanupEntry, ...]

    def to_dict(self) -> dict:
        return {
            "project_root": self.project_root,
            "created_at": self.created_at,
            "entries": [asdict(entry) for entry in self.entries],
        }


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _validated_target(project_root: Path, category: str, relative_name: str | None) -> Path:
    if category not in ARTIFACT_DIRECTORIES:
        raise KeyError(f"Unknown artifact category: {category}")
    allowed_root = (project_root / ARTIFACT_DIRECTORIES[category]).resolve()
    candidate = allowed_root if relative_name is None else (allowed_root / relative_name).resolve()
    if candidate == project_root or not _is_relative_to(candidate, allowed_root):
        raise UnsafeCleanupTarget(
            f"Refusing cleanup target outside {allowed_root}: {candidate}"
        )
    if relative_name is not None and candidate == allowed_root:
        raise UnsafeCleanupTarget("A named cleanup target cannot resolve to its category root.")
    return candidate


def build_cleanup_plan(
    project_root: str | Path,
    selections: Mapping[str, Iterable[str] | None],
) -> CleanupPlan:
    """Build a non-destructive plan.

    A category value of ``None`` selects its entire generated-artifact root.
    A sequence selects individual tokenizer names, dataset/tokenizer paths, or
    experiment names. Empty sequences select nothing.
    """

    root = Path(project_root).resolve()
    entries: list[CleanupEntry] = []
    for category, names in selections.items():
        selected_names = [None] if names is None else list(names)
        for name in selected_names:
            candidate = _validated_target(root, category, name)
            kind = "directory" if candidate.is_dir() else "file" if candidate.is_file() else "missing"
            entries.append(
                CleanupEntry(
                    category=category,
                    path=str(candidate),
                    exists=candidate.exists(),
                    kind=kind,
                )
            )
    return CleanupPlan(
        project_root=str(root),
        created_at=datetime.now(timezone.utc).isoformat(),
        entries=tuple(entries),
    )


def build_full_reset_plan(project_root: str | Path) -> CleanupPlan:
    """Plan removal of every generated artifact needed for a clean rerun.

    This includes the preserved legacy tokenizer/data as well as all versioned
    tokenizers, prepared datasets, checkpoints and experiment outputs. Source
    notebooks, Python modules, tests, configuration and the project root are
    outside the allowlist and cannot be selected by this plan.
    """

    return build_cleanup_plan(
        project_root,
        {category: None for category in ARTIFACT_DIRECTORIES},
    )


def save_cleanup_report(
    plan: CleanupPlan,
    *,
    report_dir: str | Path | None = None,
) -> Path:
    """Persist the exact dry-run/deletion plan outside deletable categories."""

    root = Path(plan.project_root)
    destination_dir = Path(report_dir) if report_dir else root / "project_reset_reports"
    destination_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = destination_dir / f"cleanup_plan_{stamp}.json"
    suffix = 1
    while destination.exists():
        destination = destination_dir / f"cleanup_plan_{stamp}_{suffix}.json"
        suffix += 1
    destination.write_text(
        json.dumps(plan.to_dict(), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return destination


def execute_cleanup(
    plan: CleanupPlan,
    *,
    dry_run: bool = True,
    confirmation: str = "",
    save_report: bool = True,
) -> dict:
    """Preview or execute a plan after re-validating every resolved path."""

    report_path = save_cleanup_report(plan) if save_report else None
    if dry_run:
        return {
            "status": "dry_run",
            "deleted": [],
            "report_path": str(report_path) if report_path else None,
            "plan": plan.to_dict(),
        }
    if confirmation != CONFIRMATION_PHRASE:
        raise PermissionError(
            f"Actual deletion requires CONFIRM_RESET = {CONFIRMATION_PHRASE!r}."
        )

    root = Path(plan.project_root).resolve()
    deleted: list[str] = []
    for entry in plan.entries:
        candidate = Path(entry.path).resolve()
        allowed_root = (root / ARTIFACT_DIRECTORIES[entry.category]).resolve()
        if candidate == root or not _is_relative_to(candidate, allowed_root):
            raise UnsafeCleanupTarget(f"Unsafe target discovered during execution: {candidate}")
        if not candidate.exists():
            continue
        if candidate.is_dir():
            shutil.rmtree(candidate)
        else:
            candidate.unlink()
        deleted.append(str(candidate))
    return {
        "status": "deleted",
        "deleted": deleted,
        "report_path": str(report_path) if report_path else None,
    }
