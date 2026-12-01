"""Plan and rebuild cumulative LeRobot datasets by logical episode."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Collection
from pathlib import Path

from vla_data.episode_tags import EPISODE_TAG_LABELS, episode_tags
from vla_data.export.camera_transform import (
    camera_export_transform_contract,
    has_current_camera_export_transform,
)
from vla_data.publish.local import InvalidDatasetRootError, validate_dataset_root
from vla_data.publish.task_normalization import published_provenance

WORKER = Path(__file__).with_name("_merge_worker.py")

# Baseline revisions exported before the wrist 180-degree camera contract
# existed. A missing per-row camera contract is only interpreted as "legacy
# unrotated pixels" for these explicitly registered revisions; any other
# lineage fails closed instead of guessing an orientation. Entries are full
# immutable audited SHAs only (never HEAD, branch names, or short SHAs).
LEGACY_CAMERA_BASELINE_REVISIONS: frozenset[str] = frozenset(
    {
        # PPPPPPilot/VLADexData cumulative baseline, 5 episodes, exported
        # before the wrist 180-degree contract; read-only audit confirmed
        # 5/5 provenance rows lack camera_transforms.
        "5557ba134c6d19dd47b468a38a8396c780aeea5e",
    }
)


class UnverifiableProvenanceError(InvalidDatasetRootError):
    """A source run cannot be identified without inventing provenance."""


def _normalized_camera_provenance(
    source: dict, *, baseline_index: int, legacy_lineage: bool
) -> dict:
    """Normalize a baseline row and identify the one supported legacy migration."""

    recorded = source.get("camera_transforms")
    if recorded is None:
        if not legacy_lineage:
            raise UnverifiableProvenanceError(
                "baseline row lacks a camera transform contract and its "
                "revision is not a registered pre-camera-transform lineage"
            )
        return {
            **source,
            "camera_transforms": camera_export_transform_contract(),
            "camera_transform_migration": {
                "source_contract": "legacy_unrecorded_orientation",
                "wrist_rotation_deg_applied": 180,
                "stage": "cumulative_lerobot_rebuild",
                "baseline_episode_index": baseline_index,
            },
        }
    if not has_current_camera_export_transform(recorded):
        raise UnverifiableProvenanceError(
            "baseline has an unsupported camera transform contract"
        )
    return {**source, "camera_transforms": camera_export_transform_contract()}


def _require_current_incoming_camera_provenance(source: dict) -> dict:
    """Incoming data must be rebuilt directly from Curated with this exporter."""

    if not has_current_camera_export_transform(source.get("camera_transforms")):
        raise UnverifiableProvenanceError(
            "incoming dataset lacks the current camera transform contract; "
            "rebuild it directly from Curated"
        )
    return {**source, "camera_transforms": camera_export_transform_contract()}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_key(row: dict) -> tuple[str, str, str, str]:
    """Use immutable RAW bytes plus the exact clean source run and task."""

    raw_hash = row.get("source_raw_sha256")
    raw_kind = row.get("source_raw_kind")
    original_task_hash = row.get("source_original_task_sha256")
    curated = row.get("curated_path")
    if original_task_hash is None:
        if not isinstance(curated, str):
            raise UnverifiableProvenanceError("source has no original task evidence")
        try:
            metadata = json.loads((Path(curated) / "metadata.json").read_text())
            instruction = metadata["language_instruction"]
            if not isinstance(instruction, str) or not instruction.strip():
                raise ValueError("empty original task")
            original_task_hash = hashlib.sha256(instruction.encode()).hexdigest()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise UnverifiableProvenanceError("cannot verify original task") from exc
    try:
        published_provenance(row, original_task_hash)
    except ValueError as exc:
        raise UnverifiableProvenanceError(str(exc)) from exc
    if raw_kind is None:
        if not isinstance(curated, str):
            raise UnverifiableProvenanceError("source has no captured RAW kind")
        try:
            report = json.loads((Path(curated) / "cleaning_report.json").read_text())
            raw_kind = report["source_provenance"]["dataset_status"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise UnverifiableProvenanceError(
                "cannot verify captured RAW kind"
            ) from exc
    if not isinstance(raw_kind, str) or not raw_kind or "SYNTHETIC" in raw_kind.upper():
        raise UnverifiableProvenanceError("synthetic or unknown RAW source kind")
    if raw_hash is None:
        if not isinstance(curated, str):
            raise UnverifiableProvenanceError("source has no captured RAW identity")
        metadata_path = Path(curated) / "metadata.json"
        try:
            metadata = json.loads(metadata_path.read_text())
            raw_path = Path(metadata["source_episode_path"])
            raw_hash = _sha256(raw_path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise UnverifiableProvenanceError(
                f"cannot verify captured RAW identity for {row.get('source_episode_id')}"
            ) from exc
    if not isinstance(raw_hash, str) or len(raw_hash) != 64:
        raise UnverifiableProvenanceError("invalid captured RAW SHA-256")
    identity = {
        "source_raw_sha256": raw_hash,
        "source_episode_id": row["source_episode_id"],
        "source_start_index": row["source_start_index"],
        "source_end_index": row["source_end_index"],
        # Retain the legacy identity field name and its original RAW-task hash.
        # A publication label correction must not change deduplication keys.
        "task_instruction_sha256": original_task_hash,
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    stored = row.get("source_run_key")
    if stored is not None and stored != key:
        raise UnverifiableProvenanceError(
            "stored source run key differs from RAW evidence"
        )
    return key, raw_hash, raw_kind, original_task_hash


def plan_logical_merge(
    incoming_root: str | Path,
    baseline_root: str | Path | None,
    *,
    baseline_revision: str | None = None,
    source_export_fingerprint: str,
    legacy_camera_baseline_revisions: Collection[str] | None = None,
    historical_source_run_keys: Collection[str] | None = None,
) -> dict:
    """Return an auditable plan; never conflate task identity with episode identity."""

    incoming = validate_dataset_root(incoming_root)
    baseline = validate_dataset_root(baseline_root) if baseline_root else None
    if baseline is not None and (
        baseline["fps"] != incoming["fps"]
        or baseline["info"]["features"] != incoming["info"]["features"]
    ):
        raise InvalidDatasetRootError(
            "baseline/incoming LeRobot FPS or features differ"
        )
    registered_legacy = (
        LEGACY_CAMERA_BASELINE_REVISIONS
        if legacy_camera_baseline_revisions is None
        else frozenset(legacy_camera_baseline_revisions)
    )
    legacy_lineage = bool(
        baseline is not None and baseline_revision in registered_legacy
    )
    prior = baseline["provenance"] if baseline else []
    info = baseline["info"] if baseline else {}
    known = _validated_source_keys(info.get("published_source_run_keys", []))
    known |= _validated_source_keys(list(historical_source_run_keys or []))
    exclusions = {}
    records = info.get("excluded_source_runs", [])
    if not isinstance(records, list):
        raise InvalidDatasetRootError("excluded source runs must be a list")
    for record in records:
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("reason"), str)
            or not record["reason"].strip()
        ):
            raise InvalidDatasetRootError("invalid source exclusion record")
        key = next(iter(_validated_source_keys([record.get("source_run_key")])))
        if key in exclusions:
            raise InvalidDatasetRootError("duplicate source exclusion record")
        if (
            "source_provenance" in record
            and _source_key(record["source_provenance"])[0] != key
        ):
            raise InvalidDatasetRootError("source exclusion identity mismatch")
        exclusions[key] = record
    known.update(exclusions)
    existing: set[str] = set()
    rows = []
    baseline_wrist_rotation_indices = []
    for merged_index, source in enumerate(prior):
        legacy_camera_contract = source.get("camera_transforms") is None
        source = _normalized_camera_provenance(
            source, baseline_index=merged_index, legacy_lineage=legacy_lineage
        )
        if legacy_camera_contract:
            baseline_wrist_rotation_indices.append(merged_index)
        key, raw_hash, raw_kind, original_task_hash = _source_key(source)
        source = published_provenance(source, original_task_hash)
        if key in existing:
            raise UnverifiableProvenanceError("baseline contains duplicate source runs")
        existing.add(key)
        rows.append(
            {
                **source,
                "lerobot_episode_index": merged_index,
                "source_run_key": key,
                "source_raw_sha256": raw_hash,
                "source_raw_kind": raw_kind,
                "source_original_task_sha256": original_task_hash,
            }
        )
    # Current HF membership is authoritative. A key previously published but
    # absent from the current baseline is a deletion, not a new local episode.
    known.update(existing)
    excluded_keys = known - existing
    exclusions = {
        key: exclusions.get(
            key,
            {
                "source_run_key": key,
                "reason": "deleted_from_hf_repository",
                "observed_revision": baseline_revision,
            },
        )
        for key in sorted(excluded_keys)
    }
    append_indices = []
    duplicate_indices = []
    excluded_indices = []
    incoming_seen: set[str] = set()
    for local_index, source in enumerate(incoming["provenance"]):
        source = _require_current_incoming_camera_provenance(source)
        key, raw_hash, raw_kind, original_task_hash = _source_key(source)
        source = published_provenance(source, original_task_hash)
        if key in incoming_seen:
            raise UnverifiableProvenanceError("incoming batch repeats a source run")
        incoming_seen.add(key)
        if key in excluded_keys:
            excluded_indices.append(local_index)
            continue
        if key in existing:
            duplicate_indices.append(local_index)
            continue
        existing.add(key)
        known.add(key)
        append_indices.append(local_index)
        rows.append(
            {
                **source,
                "lerobot_episode_index": len(rows),
                "source_run_key": key,
                "source_raw_sha256": raw_hash,
                "source_raw_kind": raw_kind,
                "source_original_task_sha256": original_task_hash,
                "upload_batch_id": source_export_fingerprint,
            }
        )
    incoming_lengths = [row["transition_count"] for row in incoming["provenance"]]
    old_frames = sum(row["transition_count"] for row in prior)
    appended_frames = sum(incoming_lengths[index] for index in append_indices)
    return {
        "camera_transforms": camera_export_transform_contract(),
        "baseline_revision": baseline_revision,
        "baseline_episodes": len(prior),
        "baseline_frames": old_frames,
        "incoming_episodes": len(incoming_lengths),
        "incoming_frames": sum(incoming_lengths),
        "already_present": len(duplicate_indices),
        "duplicate_indices": duplicate_indices,
        "excluded_count": len(excluded_indices),
        "excluded_indices": excluded_indices,
        "to_append": len(append_indices),
        "append_indices": append_indices,
        "appended_frames": appended_frames,
        "baseline_wrist_rotation_indices": baseline_wrist_rotation_indices,
        "requires_camera_transform_migration": bool(baseline_wrist_rotation_indices),
        "merged_episodes": len(rows),
        "merged_frames": old_frames + appended_frames,
        "provenance": rows,
        "published_source_run_keys": sorted(known),
        "excluded_source_runs": list(exclusions.values()),
    }


def _validated_source_keys(value) -> set[str]:
    if (
        not isinstance(value, list)
        or any(
            not isinstance(key, str)
            or len(key) != 64
            or any(c not in "0123456789abcdef" for c in key)
            for key in value
        )
        or len(value) != len(set(value))
    ):
        raise InvalidDatasetRootError("invalid published source-run key registry")
    return set(value)


def rebuild_logical_dataset(
    incoming_root: str | Path,
    baseline_root: str | Path | None,
    plan: dict,
    output_root: str | Path,
    *,
    lerobot_python: str,
) -> dict:
    """Use LeRobot's writer for a complete, isolated dataset-level rebuild."""

    output = Path(output_root)
    if output.exists():
        raise InvalidDatasetRootError("merged output root already exists")
    request = {
        "incoming_root": str(Path(incoming_root).resolve()),
        "baseline_root": str(Path(baseline_root).resolve()) if baseline_root else None,
        "append_indices": plan["append_indices"],
        "baseline_wrist_rotation_indices": plan["baseline_wrist_rotation_indices"],
        "camera_transforms": plan["camera_transforms"],
        "output_root": str(output.resolve()),
    }
    env = dict(os.environ)
    env["HF_DATASETS_CACHE"] = str(output.parent / "hf_datasets_cache")
    completed = subprocess.run(
        [lerobot_python, "-B", str(WORKER)],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        check=False,
        timeout=10800,
        env=env,
    )
    if completed.returncode or not completed.stdout.strip():
        raise InvalidDatasetRootError(
            f"LeRobot merge worker failed: {(completed.stderr or completed.stdout)[-500:]}"
        )
    result = json.loads(completed.stdout)
    if not result.get("ok"):
        raise InvalidDatasetRootError(f"LeRobot merge failed: {result.get('error')}")
    provenance = output / "meta" / "source_provenance.jsonl"
    provenance.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in plan["provenance"])
    )
    info_path = output / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["published_source_run_keys"] = plan["published_source_run_keys"]
    info["excluded_source_runs"] = plan["excluded_source_runs"]
    info_path.write_text(json.dumps(info, indent=4, sort_keys=True) + "\n")
    _write_episode_tags(output, plan["provenance"])
    if (
        result["episodes"] != plan["merged_episodes"]
        or result["frames"] != plan["merged_frames"]
    ):
        raise InvalidDatasetRootError("merged counts differ from logical plan")
    validate_dataset_root(output)
    return result


def _write_episode_tags(output: Path, provenance: list[dict]) -> None:
    """Annotate final HF episode metadata after LeRobot has rebuilt the data."""
    tagged = {
        source["lerobot_episode_index"]: tags
        for source in provenance
        if (tags := episode_tags(source))
    }
    if not tagged:
        return
    path = output / "meta" / "episodes.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for row in rows:
        tags = tagged.get(row["episode_index"])
        if tags:
            row["episode_tags"] = tags
            row["episode_tag_labels"] = [EPISODE_TAG_LABELS[tag] for tag in tags]
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
        ),
        encoding="utf-8",
    )
