"""Production dataset runners that delegate every episode to frozen processors."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from vla_data.batch.discovery import (
    CuratedEpisodeInput,
    DiscoveryIssue,
    DiscoveryResult,
    RawEpisodeInput,
    canonical_episode_id,
    discover_curated_episodes,
    discover_raw_episodes,
)
from vla_data.batch.status import DatasetRunResult, EpisodeResult
from vla_data.batch.summary import build_summary, load_summary, write_summary
from vla_data.cleaning.build_curated_v1 import build_curated_v1
from vla_data.cleaning.intervention import (
    classify_interventions,
    intervention_fingerprint,
)
from vla_data.contracts.curated_v1 import CURATED_SCHEMA_NAME, CURATED_SCHEMA_VERSION
from vla_data.io.curated_episode import CuratedEpisode
from vla_data.quality.evaluator import (
    HAND_ONLY_CONTRACT,
    MIN_EPISODE_FRAMES,
    evaluate_episode,
    minimum_episode_frames,
)
from vla_data.quality.report import (
    QUALITY_SCHEMA_NAME,
    QUALITY_SCHEMA_VERSION,
    QUALITY_STATUSES,
)
from vla_data.validation.curated_v1 import validate_curated_episode


class BatchConfigurationError(ValueError):
    """Invalid global input or runner configuration."""


CURATOR_TIMEOUT_S = 1800
CURATOR_MODULE = "sg100_teleop.data_collection.build_curated_episode"


def build_curated_dataset(
    input_root: str | Path,
    output_root: str | Path,
    *,
    episode: str | None = None,
    workers: int = 1,
    force: bool = False,
    dry_run: bool = False,
    expert_exclude: Iterable[str] = (),
    dagger: bool = False,
    avp_python: str | Path | None = None,
    avp_root: str | Path | None = None,
) -> DatasetRunResult:
    """Discover RAW episodes and invoke the existing D2 builder independently.

    A real-robot DAgger batch (``dagger``) takes hand-only takeover episodes only. Their expert
    masks are kept by the AVP curator, which runs in its own interpreter (``avp_python``,
    ``avp_root``) per episode; the unmasked D2 builder refuses them. A normal batch is unchanged
    and refuses them too.
    """

    started = time.monotonic()
    _validate_workers(workers)
    curator = _curator(dagger, avp_python, avp_root)
    excluded = {canonical_episode_id(value) for value in expert_exclude}
    discovery = discover_raw_episodes(input_root, episode=episode)
    root = Path(output_root).resolve()
    if not dry_run:
        _prepare_output_root(root)

    issue_results = _raw_issue_results(discovery.issues, root)

    def process(item: RawEpisodeInput) -> EpisodeResult:
        target = root / item.episode_id
        if dagger != _is_hand_only(item.media_path):
            return _failed(
                item.episode_id,
                "build",
                item.raw_path,
                target,
                ValueError(_contract_message(dagger)),
            )
        if (
            not force
            and _curated_is_complete(target)
            and _intervention_source_matches(item.media_path, target)
            and _curated_is_hand_only(target) == dagger
        ):
            count = CuratedEpisode.load(target).transition_count
            return EpisodeResult(
                item.episode_id,
                "SKIPPED",
                "build",
                str(item.raw_path),
                str(target),
                "existing Curated v1 output is complete and valid",
                transitions_total=count,
                transitions_valid=count,
            )
        if dry_run:
            return EpisodeResult(
                item.episode_id,
                "WOULD_PROCESS",
                "build",
                str(item.raw_path),
                str(target),
                "WOULD_PROCESS",
            )
        temporary_root = Path(
            tempfile.mkdtemp(prefix=f".{item.episode_id}.build-", dir=root)
        )
        try:
            if dagger:
                _run_curator(curator, item.raw_path, temporary_root)
                built = temporary_root / item.episode_id
            else:
                status = (
                    "EXCLUDE_FROM_EXPERT_TRAINING"
                    if item.episode_id in excluded
                    else "REVIEW_REQUIRED"
                )
                built = build_curated_v1(
                    item.raw_path,
                    temporary_root,
                    media_root=item.media_path,
                    expert_training_status=status,
                )
            validation = validate_curated_episode(CuratedEpisode.load(built))
            if not validation.passed:
                raise ValueError("; ".join(validation.errors))
            _publish_directory(built, target)
            return EpisodeResult(
                item.episode_id,
                "SUCCESS",
                "build",
                str(item.raw_path),
                str(target),
                transitions_total=validation.transition_count,
                transitions_valid=validation.transition_count,
            )
        except Exception as exc:  # noqa: BLE001 - isolate one bad episode
            return _failed(item.episode_id, "build", item.raw_path, target, exc)
        finally:
            shutil.rmtree(temporary_root, ignore_errors=True)

    processed = _dispatch(discovery.episodes, process, workers)
    results = tuple(
        sorted((*processed, *issue_results), key=lambda item: item.episode_id)
    )
    summary = build_summary("build", results, discovery.issues)
    if not dry_run:
        if dagger:
            summary["dagger_stats"] = _dagger_stats(results)
        else:
            summary["intervention_stats"] = _build_intervention_stats(
                results, discovery.episodes
            )
    summary_path = None
    if not dry_run:
        summary_path = write_summary(root / "dataset_build_summary.json", summary)
    return DatasetRunResult(
        "build", results, summary, summary_path, time.monotonic() - started
    )


def _curator(
    dagger: bool, avp_python: str | Path | None, avp_root: str | Path | None
) -> dict | None:
    """The AVP curator command of a DAgger batch; nothing to run for a normal batch."""

    if not dagger:
        return None
    # The venv symlink path is essential: resolving it loses the virtual environment.
    python = Path(avp_python or "").expanduser().absolute()
    root = Path(avp_root or "").expanduser().resolve()
    if not python.is_file() or not root.is_dir():
        raise BatchConfigurationError(
            "a DAgger batch needs the AVP curator: avp_python and avp_root"
        )
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    environment["PYTHONPATH"] = os.pathsep.join(
        value for value in (str(root), os.environ.get("PYTHONPATH")) if value
    )
    probe = subprocess.run(
        [str(python), "-c", f"import {CURATOR_MODULE}"],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
        shell=False,
    )
    if probe.returncode:
        raise BatchConfigurationError(
            f"the AVP curator cannot be imported under {root}: {_tail(probe.stderr)}"
        )
    return {
        "command": [str(python), "-m", CURATOR_MODULE],
        "root": root,
        "environment": environment,
    }


def _run_curator(curator: dict, raw_path: Path, output_root: Path) -> None:
    """Build one hand-only episode with the AVP curator, in its own interpreter."""

    completed = subprocess.run(
        [*curator["command"], str(raw_path), "--output-dir", str(output_root)],
        cwd=curator["root"],
        env=curator["environment"],
        capture_output=True,
        text=True,
        check=False,
        timeout=CURATOR_TIMEOUT_S,
        shell=False,
    )
    if completed.returncode:
        raise ValueError(
            "AVP_CURATOR_FAILED: the AVP curator did not accept the episode: "
            + _tail(completed.stdout + completed.stderr)
        )


def _tail(text: str, limit: int = 600) -> str:
    lines = [line for line in str(text).strip().splitlines() if line.strip()]
    return " | ".join(lines)[-limit:] or "no output"


def _is_hand_only(media_path: Path) -> bool:
    """Whether a RAW episode declares the hand-only contract in its sidecar."""

    try:
        sidecar = json.loads((media_path / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        isinstance(sidecar, dict)
        and sidecar.get("label_contract") == HAND_ONLY_CONTRACT
    )


def _curated_is_hand_only(path: Path) -> bool | None:
    """The contract of an existing Curated episode; None when it cannot be read."""

    try:
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(metadata, dict):
        return None
    return metadata.get("label_contract") == HAND_ONLY_CONTRACT


def _contract_message(dagger: bool) -> str:
    if dagger:
        return (
            "DAGGER_BATCH_REQUIRES_HAND_ONLY: a real-robot DAgger batch takes "
            "hand_only_v1 takeover episodes only"
        )
    return (
        "HAND_ONLY_REQUIRES_DAGGER_BATCH: hand_only_v1 RAW is cleaned by the "
        "mask-preserving AVP curator; mark the batch as real-robot DAgger data"
    )


def _dagger_stats(results: tuple[EpisodeResult, ...]) -> dict[str, object]:
    """What a DAgger batch kept: episodes, their transitions and which joints carry labels."""

    totals: dict[str, object] = {
        "episodes": 0,
        "transition_count": 0,
        "labelled_transitions": 0,
        "labelled_joint_count": 0,
    }
    columns = np.zeros(17, dtype=bool)
    for result in results:
        if result.status not in {"SUCCESS", "SKIPPED"} or result.output_path is None:
            continue
        with np.load(
            Path(result.output_path) / "trajectory.npz", allow_pickle=False
        ) as archive:
            mask = np.asarray(archive["expert_action_mask"], dtype=bool)
        totals["episodes"] = int(totals["episodes"]) + 1
        totals["transition_count"] = int(totals["transition_count"]) + int(
            mask.shape[0]
        )
        totals["labelled_transitions"] = int(totals["labelled_transitions"]) + int(
            np.count_nonzero(mask.any(axis=1))
        )
        columns |= mask.any(axis=0)
    totals["labelled_joint_count"] = int(np.count_nonzero(columns))
    return totals


def validate_curated_dataset(
    input_root: str | Path,
    output_root: str | Path | None = None,
    *,
    episode: str | None = None,
    workers: int = 1,
    force: bool = False,
    dry_run: bool = False,
    planned_episodes: Iterable[str] = (),
) -> DatasetRunResult:
    """Independently validate each Curated episode and write a compact summary."""

    started = time.monotonic()
    _validate_workers(workers)
    discovery = _curated_discovery(
        input_root, episode=episode, dry_run=dry_run, planned_episodes=planned_episodes
    )
    root = Path(output_root if output_root is not None else input_root).resolve()
    summary_file = root / "dataset_validation_summary.json"
    previous = load_summary(summary_file, "vla_dataset_validation_summary")
    previous_results = _previous_results(previous)
    if not dry_run:
        _prepare_output_root(root)

    def process(item: CuratedEpisodeInput) -> EpisodeResult:
        prior = previous_results.get(item.episode_id)
        if (
            not force
            and prior is not None
            and prior.get("status") in {"SUCCESS", "WARNING", "SKIPPED"}
            and _curated_is_complete(item.episode_path)
        ):
            total = int(prior.get("transitions_total", 0))
            valid = int(prior.get("transitions_valid", total))
            return EpisodeResult(
                item.episode_id,
                "SKIPPED",
                "validation",
                str(item.episode_path),
                str(summary_file),
                "previous validation completion is current",
                outcome=str(prior.get("outcome", "PASS")),
                transitions_total=total,
                transitions_valid=valid,
            )
        if dry_run:
            return EpisodeResult(
                item.episode_id,
                "WOULD_PROCESS",
                "validation",
                str(item.episode_path),
                str(summary_file),
                "WOULD_PROCESS",
            )
        try:
            loaded = CuratedEpisode.load(item.episode_path)
            report = validate_curated_episode(loaded)
            if not report.passed:
                return EpisodeResult(
                    item.episode_id,
                    "FAILED",
                    "validation",
                    str(item.episode_path),
                    str(summary_file),
                    "; ".join(report.errors),
                    "CuratedValidationError",
                    outcome=report.quality,
                    transitions_total=report.transition_count,
                )
            status = "WARNING" if report.quality == "WARN" else "SUCCESS"
            return EpisodeResult(
                item.episode_id,
                status,
                "validation",
                str(item.episode_path),
                str(summary_file),
                "; ".join(report.warnings) or None,
                outcome=report.quality,
                transitions_total=report.transition_count,
                transitions_valid=report.transition_count,
            )
        except Exception as exc:  # noqa: BLE001 - isolate one bad episode
            return _failed(
                item.episode_id,
                "validation",
                item.episode_path,
                summary_file,
                exc,
            )

    processed = _dispatch(discovery.episodes, process, workers)
    issue_results = _curated_issue_results(discovery.issues, "validation", summary_file)
    results = tuple(
        sorted((*processed, *issue_results), key=lambda item: item.episode_id)
    )
    summary = build_summary("validation", results, discovery.issues)
    summary_path = None if dry_run else write_summary(summary_file, summary)
    return DatasetRunResult(
        "validation", results, summary, summary_path, time.monotonic() - started
    )


def quality_dataset(
    input_root: str | Path,
    output_root: str | Path,
    *,
    episode: str | None = None,
    workers: int = 1,
    force: bool = False,
    dry_run: bool = False,
    planned_episodes: Iterable[str] = (),
) -> DatasetRunResult:
    """Invoke the existing D3 evaluator once per isolated Curated episode."""

    started = time.monotonic()
    _validate_workers(workers)
    discovery = _curated_discovery(
        input_root, episode=episode, dry_run=dry_run, planned_episodes=planned_episodes
    )
    root = Path(output_root).resolve()
    if not dry_run:
        _prepare_output_root(root)

    def process(item: CuratedEpisodeInput) -> EpisodeResult:
        target = root / item.episode_id
        completed = _quality_completion(
            target, item.episode_id, _minimum(item.episode_path)
        )
        if (
            not force
            and completed is not None
            and _curated_is_complete(item.episode_path)
        ):
            outcome, count, clean_count, reason = completed
            return EpisodeResult(
                item.episode_id,
                "SKIPPED",
                "quality",
                str(item.episode_path),
                str(target),
                reason or "existing D3 quality artifacts are complete and valid",
                outcome=outcome,
                transitions_total=count,
                transitions_valid=clean_count,
            )
        if dry_run:
            return EpisodeResult(
                item.episode_id,
                "WOULD_PROCESS",
                "quality",
                str(item.episode_path),
                str(target),
                "WOULD_PROCESS",
            )
        temporary_root = Path(
            tempfile.mkdtemp(prefix=f".{item.episode_id}.quality-", dir=root)
        )
        temporary_output = temporary_root / item.episode_id
        try:
            result = evaluate_episode(item.episode_path, temporary_output)
            _publish_directory(temporary_output, target)
            return EpisodeResult(
                item.episode_id,
                result.status,
                "quality",
                str(item.episode_path),
                str(target),
                "; ".join(result.exclusion_reasons),
                outcome=result.status,
                transitions_total=result.transition_count,
                transitions_valid=result.clean_transition_count,
            )
        except Exception as exc:  # noqa: BLE001 - isolate one bad episode
            return _failed(item.episode_id, "quality", item.episode_path, target, exc)
        finally:
            shutil.rmtree(temporary_root, ignore_errors=True)

    processed = _dispatch(discovery.episodes, process, workers)
    issue_results = _curated_issue_results(discovery.issues, "quality", root)
    results = tuple(
        sorted((*processed, *issue_results), key=lambda item: item.episode_id)
    )
    summary = build_summary("quality", results, discovery.issues)
    summary_path = None
    if not dry_run:
        summary_path = write_summary(root / "dataset_quality_summary.json", summary)
    return DatasetRunResult(
        "quality", results, summary, summary_path, time.monotonic() - started
    )


def run_pipeline(
    input_root: str | Path,
    work_root: str | Path,
    *,
    stages: Iterable[str] = ("curated", "validate", "quality"),
    episode: str | None = None,
    workers: int = 1,
    force: bool = False,
    dry_run: bool = False,
    expert_exclude: Iterable[str] = (),
    dagger: bool = False,
    avp_python: str | Path | None = None,
    avp_root: str | Path | None = None,
) -> dict[str, DatasetRunResult]:
    """Convenience orchestration only; stage runners remain independently usable."""

    selected = tuple(stages)
    allowed = ("curated", "validate", "quality")
    if not selected or len(set(selected)) != len(selected):
        raise BatchConfigurationError("stages must be a non-empty unique sequence")
    if any(stage not in allowed for stage in selected):
        raise BatchConfigurationError(f"stages must be selected from {allowed}")
    if tuple(sorted(selected, key=allowed.index)) != selected:
        raise BatchConfigurationError(
            "stages must follow curated,validate,quality order"
        )
    root = Path(work_root).resolve()
    results: dict[str, DatasetRunResult] = {}
    if "curated" in selected:
        results["curated"] = build_curated_dataset(
            input_root,
            root / "curated",
            episode=episode,
            workers=workers,
            force=force,
            dry_run=dry_run,
            expert_exclude=expert_exclude,
            dagger=dagger,
            avp_python=avp_python,
            avp_root=avp_root,
        )
    curated_root = root / "curated"
    # A dry-run build stage materializes nothing, so downstream stages would
    # otherwise fail discovering a Curated root that does not exist yet.  Project
    # the episodes the build stage plans to publish instead.
    planned_episodes: tuple[str, ...] = ()
    if dry_run and not curated_root.is_dir() and "curated" in results:
        planned_episodes = tuple(
            item.episode_id
            for item in results["curated"].results
            if item.status in {"WOULD_PROCESS", "SKIPPED"}
        )
    if "validate" in selected:
        results["validate"] = validate_curated_dataset(
            curated_root,
            root / "validation",
            episode=episode,
            workers=workers,
            force=force,
            dry_run=dry_run,
            planned_episodes=planned_episodes,
        )
    if "quality" in selected:
        results["quality"] = quality_dataset(
            curated_root,
            root / "quality",
            episode=episode,
            workers=workers,
            force=force,
            dry_run=dry_run,
            planned_episodes=planned_episodes,
        )
    return results


def _dispatch[ItemT](
    items: Iterable[ItemT],
    processor: Callable[[ItemT], EpisodeResult],
    workers: int,
) -> tuple[EpisodeResult, ...]:
    values = tuple(items)
    if workers == 1:
        return tuple(processor(item) for item in values)
    completed: list[EpisodeResult] = []
    with ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="vla-episode"
    ) as pool:
        future_items = {pool.submit(processor, item): item for item in values}
        for future in as_completed(future_items):
            completed.append(future.result())
    return tuple(sorted(completed, key=lambda item: item.episode_id))


def _curated_discovery(
    input_root: str | Path,
    *,
    episode: str | None,
    dry_run: bool,
    planned_episodes: Iterable[str],
) -> DiscoveryResult:
    """Discover Curated episodes, or project planned ones during a dry run."""

    if dry_run and planned_episodes and not Path(input_root).is_dir():
        selected = canonical_episode_id(episode) if episode is not None else None
        identifiers = sorted(
            {canonical_episode_id(value) for value in planned_episodes}
        )
        root = Path(input_root)
        return DiscoveryResult(
            tuple(
                CuratedEpisodeInput(
                    episode_id=identifier,
                    numeric_id=int(identifier.removeprefix("episode_")),
                    episode_path=root / identifier,
                )
                for identifier in identifiers
                if selected is None or identifier == selected
            ),
            (),
            (),
        )
    return discover_curated_episodes(input_root, episode=episode)


def _validate_workers(workers: int) -> None:
    if isinstance(workers, bool) or int(workers) != workers or workers < 1:
        raise BatchConfigurationError("workers must be an integer >= 1")


def _prepare_output_root(root: Path) -> None:
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise BatchConfigurationError(
            f"cannot create output root {root}: {exc}"
        ) from exc
    if not root.is_dir() or not os.access(root, os.W_OK):
        raise BatchConfigurationError(f"output root is not writable: {root}")


def _publish_directory(source: Path, target: Path) -> None:
    backup: Path | None = None
    if target.exists():
        backup = target.with_name(f".{target.name}.backup-{uuid.uuid4().hex}")
        os.replace(target, backup)
    try:
        os.replace(source, target)
    except BaseException:
        if backup is not None and backup.exists() and not target.exists():
            os.replace(backup, target)
        raise
    else:
        if backup is not None:
            shutil.rmtree(backup)


def _curated_has_current_schema(path: Path) -> bool:
    try:
        episode = CuratedEpisode.load(path)
    except (OSError, ValueError, TypeError, KeyError):
        return False
    return (
        episode.metadata.get("schema_name") == CURATED_SCHEMA_NAME
        and episode.metadata.get("schema_version") == CURATED_SCHEMA_VERSION
        and (path / "cleaning_report.json").is_file()
    )


def _curated_is_complete(path: Path) -> bool:
    if not _curated_has_current_schema(path):
        return False
    try:
        return validate_curated_episode(CuratedEpisode.load(path)).passed
    except (OSError, ValueError, TypeError, KeyError):
        return False


def _intervention_source_matches(media_path: Path, target: Path) -> bool:
    """A changed annotation must never reuse a pre-intervention D2 output."""
    sidecar = media_path / "metadata.json"
    try:
        source = (
            json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
        )
        report = json.loads(
            (target / "cleaning_report.json").read_text(encoding="utf-8")
        )
        if not isinstance(source, dict):
            return False
        present = any(
            key in source for key in ("operator_intervention", "operator_interventions")
        )
        if not present:
            return "intervention_metadata_sha256" not in report
        return report.get("intervention_metadata_sha256") == intervention_fingerprint(
            source
        )
    except (OSError, ValueError, TypeError, KeyError):
        return False


def _build_intervention_stats(
    results: tuple[EpisodeResult, ...], sources: tuple[RawEpisodeInput, ...]
) -> dict[str, object]:
    origins = (
        "full_clean",
        "pre_intervention",
        "between_interventions",
        "post_intervention",
    )
    counts = {origin: 0 for origin in origins}
    totals = {
        "raw_episodes_with_intervention": 0,
        "intervention_intervals": 0,
        "contaminated_frames": 0,
        "clean_runs_recovered": 0,
        "intervention_metadata_invalid_episodes": 0,
    }
    for source in sources:
        sidecar = source.media_path / "metadata.json"
        if not sidecar.exists():
            continue
        try:
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            if not isinstance(metadata, dict):
                raise TypeError("RAW metadata is not a JSON object")
            if not any(
                key in metadata
                for key in ("operator_intervention", "operator_interventions")
            ):
                continue
            intervals = metadata.get("operator_interventions")
            if metadata.get("operator_intervention") is True or intervals:
                totals["raw_episodes_with_intervention"] += 1
            if isinstance(intervals, list):
                totals["intervention_intervals"] += len(intervals)
            with np.load(source.raw_path, allow_pickle=False) as archive:
                timestamps = np.asarray(archive["timestamp_ns"])
            annotation = classify_interventions(metadata, timestamps)
            if annotation.error is not None:
                totals["intervention_metadata_invalid_episodes"] += 1
            else:
                totals["contaminated_frames"] += int(
                    np.count_nonzero(annotation.invalid_mask)
                )
        except (OSError, ValueError, TypeError, KeyError):
            totals["intervention_metadata_invalid_episodes"] += 1
    for result in results:
        if result.status not in {"SUCCESS", "SKIPPED"} or result.output_path is None:
            continue
        root = Path(result.output_path)
        report = json.loads((root / "cleaning_report.json").read_text(encoding="utf-8"))
        episode_stats = report.get("intervention_stats")
        if episode_stats is None:
            # Historical RAW keeps byte-for-byte episode output compatibility.
            metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
            counts["full_clean"] += len(metadata["segment_offsets"]) - 1
            totals["clean_runs_recovered"] += len(metadata["segment_offsets"]) - 1
            continue
        totals["clean_runs_recovered"] += int(episode_stats["clean_runs_recovered"])
        for origin in origins:
            counts[origin] += int(episode_stats["runs_by_origin"][origin])
    return {**totals, "runs_by_origin": counts}


def _minimum(episode_path: Path) -> int:
    """The length gate of one Curated episode, read from its metadata alone."""

    try:
        metadata = json.loads(
            (episode_path / "metadata.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return MIN_EPISODE_FRAMES
    if not isinstance(metadata, dict):
        return MIN_EPISODE_FRAMES
    return minimum_episode_frames(metadata)


def _quality_completion(
    path: Path, episode_id: str, minimum: int
) -> tuple[str, int, int, str] | None:
    report_path = path / "quality_report.json"
    mask_path = path / "quality_mask.npy"
    if not report_path.is_file() or not mask_path.is_file():
        return None
    try:
        with report_path.open(encoding="utf-8") as stream:
            report = json.load(stream)
        mask = np.load(mask_path, allow_pickle=False)
        count = int(report["transition_count"])
        clean_count = int(report["clean_transition_count"])
        reasons = report.get("exclusion_reasons", [])
        config = dict(report.get("config", {}))
    except (OSError, ValueError, TypeError, KeyError):
        return None
    status = str(report.get("status"))
    if (
        report.get("schema_name") != QUALITY_SCHEMA_NAME
        or report.get("schema_version") != QUALITY_SCHEMA_VERSION
        or report.get("episode_id") != episode_id
        or status not in QUALITY_STATUSES
        or mask.dtype != np.dtype(bool)
        or mask.shape != (count,)
        or clean_count != int(np.count_nonzero(mask))
        or not isinstance(reasons, list)
        or not all(isinstance(reason, str) for reason in reasons)
    ):
        return None
    # Re-evaluate historical short episodes so resume cannot bypass the gate.
    if count < minimum and (
        config.get("min_episode_frames") != minimum
        or status != "REJECT"
        or clean_count != 0
        or not any(reason.startswith("EPISODE_TOO_SHORT:") for reason in reasons)
    ):
        return None
    return status, count, clean_count, "; ".join(reasons)


def _previous_results(
    summary: dict[str, object] | None,
) -> dict[str, dict[str, object]]:
    if summary is None or not isinstance(summary.get("results"), list):
        return {}
    return {
        str(value["episode_id"]): value
        for value in summary["results"]
        if isinstance(value, dict) and "episode_id" in value
    }


def _failed(
    episode_id: str,
    stage: str,
    input_path: Path,
    output_path: Path,
    exc: Exception,
) -> EpisodeResult:
    return EpisodeResult(
        episode_id,
        "FAILED",
        stage,
        str(input_path),
        str(output_path),
        str(exc),
        type(exc).__name__,
        outcome="FAILED",
    )


def _raw_issue_results(
    issues: Iterable[DiscoveryIssue], output_root: Path
) -> tuple[EpisodeResult, ...]:
    return tuple(
        EpisodeResult(
            issue.episode_id,
            "FAILED",
            "build",
            str(issue.path),
            str(output_root / issue.episode_id),
            issue.message,
            issue.error_type,
            outcome="FAILED",
        )
        for issue in issues
        if issue.episode_id is not None
    )


def _curated_issue_results(
    issues: Iterable[DiscoveryIssue], stage: str, output_path: Path
) -> tuple[EpisodeResult, ...]:
    return tuple(
        EpisodeResult(
            issue.episode_id,
            "FAILED",
            stage,
            str(issue.path),
            str(output_path),
            issue.message,
            issue.error_type,
            outcome="FAILED",
        )
        for issue in issues
        if issue.episode_id is not None
    )
