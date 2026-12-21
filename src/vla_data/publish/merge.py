"""Plan and rebuild cumulative LeRobot datasets by logical episode."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Collection
from pathlib import Path

from vla_data.contracts import raw_identity, source_contract as contract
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
    if raw_kind not in contract.CAPTURED_RAW_KINDS:
        raise UnverifiableProvenanceError("synthetic or unknown RAW source kind")
    if raw_hash is None:
        # Only a row published before sources stated their identity gets its RAW hashed here, and only a
        # demonstration: a takeover that states none was not cleaned by a curator that records it.
        if row.get("label_contract") == contract.LABEL_CONTRACT or not isinstance(curated, str):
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
    if not contract.is_sha256(raw_hash):
        raise UnverifiableProvenanceError("invalid captured RAW SHA-256")
    # Retain the legacy identity composition and its original RAW-task hash: a publication label correction
    # must not change deduplication keys, and a key already published stays the key of its source. A
    # takeover's key names how the takeover ended too: a row whose stated end was changed afterwards does
    # not name its own key here, and is refused below.
    key = contract.source_run_key(
        source_raw_sha256=raw_hash,
        source_episode_id=row["source_episode_id"],
        source_start_index=row["source_start_index"],
        source_end_index=row["source_end_index"],
        task_sha256=original_task_hash,
        finish_basis=row.get(contract.FINISH_BASIS),
    )
    # A row that states its RAW identity is not hashed again in its place: what is still on disk of the RAW
    # is compared with the cleaning's record, and a RAW episode that changed after it was cleaned is refused.
    # A takeover must have that record. A demonstration cleaned before any record existed is judged on what
    # it states, as before.
    if isinstance(curated, str) and Path(curated).is_dir():
        takeover = row.get("label_contract") == contract.LABEL_CONTRACT
        recorded = raw_identity.recorded_identity(curated)
        if takeover and recorded is None:
            raise UnverifiableProvenanceError("the cleaning of this takeover recorded no RAW identity")
        if recorded is not None:
            if raw_hash != recorded[contract.RAW_ARRAYS]:
                raise UnverifiableProvenanceError(
                    "the RAW episode the row names is not the one its cleaning recorded"
                )
            problems = raw_identity.identity_problems(curated, media=takeover)
            if problems:
                raise UnverifiableProvenanceError("RAW_CHANGED_AFTER_CLEANING: " + "; ".join(problems))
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
    run_ids = {row["export_run_id"] for row in rows if row.get("export_run_id") is not None}
    incoming_seen: set[str] = set()
    for local_index, source in enumerate(incoming["provenance"]):
        source = _require_current_incoming_camera_provenance(source)
        takeover = source.get("label_contract") == contract.LABEL_CONTRACT
        if takeover and not contract.is_stable_export_run_id(source.get("export_run_id")):
            raise UnverifiableProvenanceError(
                f"incoming takeover {local_index} names its run {source.get('export_run_id')!r}, which is not "
                f"{contract.EXPORT_RUN_ID_PREFIX}<source run key>; two batches may both start at "
                "episode_000000, so a takeover is named by its source: export the batch with this exporter"
            )
        if contract.stand_in(source):
            raise UnverifiableProvenanceError(
                f"incoming episode {local_index} is a test stand-in; a stand-in is never published"
            )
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
        if source.get("export_run_id") is not None and source["export_run_id"] in run_ids:
            # Another source already goes by this run id: two batches that both started at episode_000000
            # under the old numbering. They are two sources and may not share one name.
            raise UnverifiableProvenanceError(
                f"incoming episode {local_index} and a source already published both go by the run id "
                f"{source['export_run_id']!r} and are different sources; export the batch with this exporter, "
                "which names a run by its source"
            )
        if source.get("export_run_id") is not None:
            run_ids.add(source["export_run_id"])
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
        or any(not contract.is_sha256(key) for key in value)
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
    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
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
    # What the merged dataset holds of each episode, digested into the episode's provenance row: the reader
    # that finds something else there knows the episode was changed after the merge.
    stamped = _stamp_content(output, plan["provenance"], lerobot_python=lerobot_python)
    provenance.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in stamped))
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


def dataset_content(dataset_root: str | Path, *, lerobot_python: str) -> list[dict]:
    """What a dataset holds of each episode, read in the LeRobot interpreter: the digest of its stored
    vectors (state, action and, where present, the expert mask) and of each of its video files, in episode
    order."""
    request = {"root": str(Path(dataset_root).resolve())}
    # The worker reads a local dataset and reaches nothing on the Hub.
    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    completed = subprocess.run(
        [lerobot_python, "-B", str(WORKER), "content"],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        check=False,
        timeout=10800,
        env=env,
    )
    if completed.returncode or not completed.stdout.strip():
        raise InvalidDatasetRootError(
            f"LeRobot content worker failed: {(completed.stderr or completed.stdout)[-500:]}"
        )
    result = json.loads(completed.stdout)
    if not result.get("ok"):
        raise InvalidDatasetRootError(f"LeRobot content read failed: {result.get('error')}")
    return result["episodes"]


def _stamp_content(output: Path, provenance: list[dict], *, lerobot_python: str) -> list[dict]:
    """``provenance`` with each row's ``content_sha256``, the digests of the episode it became in ``output``."""
    content = dataset_content(output, lerobot_python=lerobot_python)
    if len(content) != len(provenance):
        raise InvalidDatasetRootError("merged content read does not cover every episode")
    return [dict(row, content_sha256=found) for row, found in zip(provenance, content, strict=True)]


def verify_dataset_content(dataset_root: str | Path, *, lerobot_python: str, require: bool = False) -> list[dict]:
    """Read a dataset back and compare what it holds with what its provenance rows recorded of it.

    A row that records no content digest is named when ``require`` is set, and passed otherwise: datasets
    published before the record existed have none, and then nothing is read. A recorded digest that is not
    what the files hold is a refusal: the episode's vectors, its labels or its videos were changed after the
    digests were taken.
    """
    rows = validate_dataset_root(dataset_root)["provenance"]
    missing = [f"row {row.get('lerobot_episode_index')}: records no content digest" for row in rows if row.get("content_sha256") is None]
    if require and missing:
        raise InvalidDatasetRootError(
            "; ".join(missing) + " (a takeover dataset is exported by an exporter that records what it wrote)"
        )
    if all(row.get("content_sha256") is None for row in rows):
        return []  # a dataset that records no content digests has nothing to be read back against
    content = dataset_content(dataset_root, lerobot_python=lerobot_python)
    if len(content) != len(rows):
        raise InvalidDatasetRootError("content read does not cover every provenance row")
    problems = []
    for row, found in zip(rows, content, strict=True):
        recorded = row.get("content_sha256")
        if recorded is None:
            continue
        if recorded != found:
            changed = sorted(field for field in set(recorded) | set(found) if recorded.get(field) != found.get(field))
            videos = sorted(
                camera
                for camera in set(recorded.get("videos", {})) | set(found.get("videos", {}))
                if recorded.get("videos", {}).get(camera) != found.get("videos", {}).get(camera)
            )
            problems.append(
                f"row {row.get('lerobot_episode_index')} ({row.get('export_run_id')}): content changed after its "
                f"digest was taken: {', '.join(changed)}{' videos: ' + ', '.join(videos) if videos else ''}"
            )
    if problems:
        raise InvalidDatasetRootError("; ".join(problems))
    return content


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
