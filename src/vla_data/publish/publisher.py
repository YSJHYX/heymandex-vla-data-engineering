"""Publication orchestration: safe upload, clean download, remote validation."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Collection
from datetime import UTC, datetime
from pathlib import Path

from vla_data.export.validator import validate_lerobot_export
from vla_data.publish.local import (
    NON_CANONICAL_REMOTE_FILES,
    InvalidDatasetRootError,
    build_canonical_manifest,
    build_readme,
    validate_dataset_root,
    validate_repo_id,
)
from vla_data.publish.merge import plan_logical_merge, rebuild_logical_dataset, verify_dataset_content
from vla_data.publish.remote import HFWorkerError, hf_call

STATUS_UPLOADED = "UPLOADED"
STATUS_DRY_RUN = "DRY_RUN"
STATUS_VERIFICATION_PENDING = "UPLOADED_VERIFICATION_PENDING"
FULL_SHA_PATTERN = re.compile(r"^[0-9a-f]{40}$")


class AuthRequiredError(RuntimeError):
    """No valid Hugging Face credential; give the official login command."""


class RemoteNotEmptyError(RuntimeError):
    """The remote repository holds files outside the canonical local payload."""


class RemotePrivacyError(RuntimeError):
    """The required existing dataset repository is unavailable."""


class RemoteValidationError(RuntimeError):
    """The remote snapshot does not match the local canonical dataset."""


class RealTakeoverPublicationBlocked(InvalidDatasetRootError):
    """Real-robot hand takeovers are not published: nothing roots a capture's identity yet."""


def _baseline_cache_path(repo_id: str, override: str | Path | None = None) -> Path:
    """Persistent per-repo baseline download cache root.

    ``snapshot_download`` reuses cached blobs across revisions by content SHA,
    so a stable cache directory turns repeat baseline fetches into incremental
    downloads instead of full re-downloads of the growing remote dataset.
    """

    root = (
        Path(override)
        if override is not None
        else Path(
            os.environ.get(
                "VLA_HF_BASELINE_CACHE_ROOT",
                str(Path.home() / ".cache" / "vla_hf_baseline_cache"),
            )
        )
    )
    return root / repo_id.replace("/", "__")


def publish_dataset(
    dataset_root: str | Path,
    repo_id: str,
    *,
    hf_python: str | None = None,
    lerobot_python: str | None = None,
    dry_run: bool = False,
    force: bool = False,
    verification_cache_dir: str | Path | None = None,
    baseline_cache_dir: str | Path | None = None,
    verification_mode: str = "listing",
    full_audit_every_n: int = 5,
    legacy_camera_baseline_revisions: Collection[str] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Publish a complete, locally rebuilt cumulative LeRobot revision."""

    started = time.monotonic()
    validate_repo_id(repo_id)
    layout = validate_dataset_root(dataset_root)
    manifest = build_canonical_manifest(dataset_root)
    if lerobot_python is None:
        raise InvalidDatasetRootError(
            "publication requires --lerobot-python for independent validate-lerobot"
        )
    validation = validate_lerobot_export(
        Path(dataset_root).parent, lerobot_python=lerobot_python
    )
    if not validation.passed:
        raise InvalidDatasetRootError(
            f"independent validate-lerobot failed: {validation.errors}"
        )
    # What the dataset holds is read back against what its provenance rows recorded of it. A takeover
    # dataset must record it; a demonstration published before the record exists need not, and is then
    # not read again here.
    content = (
        verify_dataset_content(dataset_root, lerobot_python=lerobot_python, require=layout["expert_mask"])
        if layout["expert_mask"] or any(row.get("content_sha256") is not None for row in layout["provenance"])
        else []
    )
    source_export_fingerprint = _source_export_fingerprint(dataset_root)
    if source_export_fingerprint is None:
        raise InvalidDatasetRootError(
            "missing valid direct D2/D3 source export fingerprint"
        )

    state = _authenticated_repo_state(repo_id, hf_python)

    with tempfile.TemporaryDirectory(prefix="vla_hf_cumulative_") as temporary:
        work = Path(temporary)
        persistent_baseline_cache = _baseline_cache_path(repo_id, baseline_cache_dir)
        persistent_baseline_cache.mkdir(parents=True, exist_ok=True)
        try:
            baseline, baseline_manifest = _download_valid_baseline(
                state,
                repo_id,
                hf_python,
                lerobot_python,
                work,
                baseline_cache_dir=persistent_baseline_cache,
            )
            baseline_info = (
                json.loads((baseline / "meta/info.json").read_text())
                if baseline
                else {}
            )
            history_keys = None
            if "published_source_run_keys" not in baseline_info:
                history = hf_call(
                    "source_history",
                    {
                        "repo_id": repo_id,
                        "revision": state["sha"],
                        "cache_dir": str(persistent_baseline_cache / "source_history"),
                    },
                    hf_python,
                )
                if history.get("resolved_sha") != state["sha"]:
                    raise RemoteValidationError(
                        "source history is not pinned to baseline"
                    )
                history_keys = history["source_run_keys"]
            plan = plan_logical_merge(
                dataset_root,
                baseline,
                baseline_revision=state["sha"] if baseline else None,
                source_export_fingerprint=source_export_fingerprint,
                legacy_camera_baseline_revisions=legacy_camera_baseline_revisions,
                historical_source_run_keys=history_keys,
            )
        except (
            RemoteNotEmptyError,
            InvalidDatasetRootError,
            RemoteValidationError,
        ) as exc:
            if not dry_run:
                raise
            return {
                "repo_id": repo_id,
                "action": "BLOCKED",
                "would_action": "BLOCKED_INVALID_BASELINE_OR_PROVENANCE",
                "reason": str(exc),
                "local_file_count": manifest["file_count"],
                "local_bytes": manifest["total_bytes"],
                "local_fingerprint": manifest["fingerprint"],
            }
        evidence = {
            "schema_name": "vla_hf_publication",
            "schema_version": 2,
            "repo_id": repo_id,
            "repo_type": "dataset",
            "account": _account(hf_python),
            "local_fingerprint": manifest["fingerprint"],
            "local_file_count": manifest["file_count"],
            "local_bytes": manifest["total_bytes"],
            "source_export_fingerprint": source_export_fingerprint,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "expert_training_statuses": layout["expert_training_statuses"],
            "local_validation": validation.evidence,
            "content_verified": len(content),
            "remote_before": {
                "private": state["private"],
                "sha": state["sha"],
                "file_count": len(state["files"]),
            },
            "merge_plan": {
                key: value
                for key, value in plan.items()
                if key
                not in {
                    "provenance",
                    "published_source_run_keys",
                    "excluded_source_runs",
                }
            },
            "tasks": layout["tasks"],
            "fps": layout["fps"],
        }
        if not plan["to_append"] and not plan["requires_camera_transform_migration"]:
            return {
                **evidence,
                "action": STATUS_DRY_RUN if dry_run else "NO_NEW_EPISODES",
                "would_action": "NO_NEW_EPISODES",
                "wall_time_s": time.monotonic() - started,
            }
        if dry_run:
            return {
                **evidence,
                "action": STATUS_DRY_RUN,
                "would_action": STATUS_UPLOADED,
                "wall_time_s": time.monotonic() - started,
            }
        if layout["expert_mask"]:
            # Nothing roots a capture's identity yet: a dataset can say that it was recorded on hardware,
            # and nothing can check that it was. So real-robot hand takeovers are not published. A dry run
            # still validates the dataset and plans the merge. Lifting the block is a reviewed change here,
            # not a switch.
            raise RealTakeoverPublicationBlocked(
                "publishing real-robot hand takeovers is blocked: no capture identity has a trust root yet, "
                "so a takeover dataset cannot be told from one that says it was recorded on hardware"
            )
        rebuilt = work / "rebuilt"
        merged = rebuild_logical_dataset(
            dataset_root, baseline, plan, rebuilt, lerobot_python=lerobot_python
        )
        merged_layout = validate_dataset_root(rebuilt)
        reload = _official_reload(
            local_root=str(rebuilt),
            remote_root=str(rebuilt),
            lerobot_python=lerobot_python,
            expected_tasks=merged_layout["tasks"],
        )
        if not reload.get("reload_pass"):
            raise InvalidDatasetRootError(
                f"merged official LeRobot reload failed: {reload.get('errors')}"
            )
        merged_manifest = build_canonical_manifest(rebuilt)
        old_paths = (
            {entry["relative_path"] for entry in baseline_manifest["files"]}
            if baseline_manifest
            else set()
        )
        new_paths = {entry["relative_path"] for entry in merged_manifest["files"]}
        obsolete_managed = sorted(old_paths - new_paths)
        (rebuilt / "README.md").write_text(
            build_readme(
                merged_layout["tasks"],
                merged_layout["fps"],
                masked=merged_layout["expert_mask"],
            )
        )
        mode = _resolve_verification_mode(
            repo_id, persistent_baseline_cache, verification_mode, full_audit_every_n
        )
        if progress:
            progress("开始上传；上传后将保留固定 commit 的独立验收记录")
        commit = hf_call(
            "upload",
            {
                "repo_id": repo_id,
                "staging_dir": str(rebuilt),
                "parent_commit": state["sha"],
                "delete_paths": obsolete_managed,
            },
            hf_python,
        )
        revision = commit["commit_sha"]
        if not FULL_SHA_PATTERN.fullmatch(revision):
            raise RemoteValidationError("upload returned an invalid commit SHA")
        receipt_dir = persistent_baseline_cache / "publications" / revision
        receipt_dir.mkdir(parents=True, exist_ok=True)
        receipt = receipt_dir / "publication.json"
        result = {
            **evidence,
            "action": STATUS_VERIFICATION_PENDING,
            "would_action": STATUS_UPLOADED,
            "commit_sha": commit["commit_sha"],
            "commit_url": commit["commit_url"],
            "codebase_tag": commit["codebase_tag"],
            "merged_validation": merged,
            "remote_validation": {"status": "PENDING", "mode": mode},
            "uploaded_file_count": merged_manifest["file_count"] + 1,
            "uploaded_bytes": merged_manifest["total_bytes"],
            "wall_time_s": time.monotonic() - started,
            "expected_fingerprint": merged_manifest["fingerprint"],
            "verification_cache_dir": str(
                Path(verification_cache_dir).absolute()
                if verification_cache_dir is not None
                else receipt_dir / "download"
            ),
        }
        # Persist commit before moving the reference or starting network checks.
        _write_publication(receipt, result)
        try:
            shutil.move(str(rebuilt), str(receipt_dir / "expected"))
        except OSError:
            result["verification_error"] = (
                "LocalReferenceError: unable to retain verification reference"
            )
            _write_publication(receipt, result)
            return result
        if progress:
            progress(f"上传成功：{revision}；开始 {mode} 验收，可中断后单独重试")
        return retry_verification(
            repo_id,
            revision,
            hf_python=hf_python,
            lerobot_python=lerobot_python,
            baseline_cache_dir=baseline_cache_dir,
            progress=progress,
        )


def _write_publication(path: Path, value: dict) -> None:
    """Atomically retain commit evidence even when validation is interrupted."""
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
        json.dump(value, file, sort_keys=True)
        name = file.name
    os.replace(name, path)


def retry_verification(
    repo_id: str,
    revision: str,
    *,
    hf_python: str | None,
    lerobot_python: str,
    baseline_cache_dir: str | Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Resume a recorded publication's verification; never upload or move tags."""
    validate_repo_id(repo_id)
    if not FULL_SHA_PATTERN.fullmatch(revision):
        raise RemoteValidationError("verification retry requires a full commit SHA")
    cache = _baseline_cache_path(repo_id, baseline_cache_dir)
    receipt_dir = cache / "publications" / revision
    receipt = receipt_dir / "publication.json"
    result = json.loads(receipt.read_text())
    if result.get("repo_id") != repo_id or result.get("commit_sha") != revision:
        raise RemoteValidationError("publication receipt does not match repo/revision")
    if result["action"] == STATUS_UPLOADED:
        return result
    expected = receipt_dir / "expected"
    try:
        if (
            build_canonical_manifest(expected)["fingerprint"]
            != result["expected_fingerprint"]
        ):
            raise RemoteValidationError("retained publication reference has changed")
        mode = result["remote_validation"]["mode"]
        if progress:
            progress(f"固定 commit {revision}：{mode} 验收，复用独立验收缓存")
        if mode == "full":
            remote_check = validate_remote(
                expected,
                repo_id,
                revision=revision,
                hf_python=hf_python,
                lerobot_python=lerobot_python,
                cache_dir=result["verification_cache_dir"],
                resume=True,
            )
        elif mode == "listing":
            remote_check = validate_remote_listing(
                expected, repo_id, revision=revision, hf_python=hf_python
            )
        else:
            raise RemoteValidationError("unknown recorded verification mode")
        _advance_verification_counter(cache, revision)
    except Exception as exc:  # noqa: BLE001 - preserve submitted commit on any audit failure
        # Do not persist raw network errors, which can carry signed URLs.
        detail = (
            exc.message
            if isinstance(exc, HFWorkerError) and exc.error_type == "HFWorkerTimeout"
            else "verification did not complete; retained commit requires retry"
        )
        result["verification_error"] = f"{type(exc).__name__}: {detail}"
        _write_publication(receipt, result)
        if progress:
            progress(f"已上传、验收未完成：{revision}；可点击重试验收，不会重新上传")
        return result
    result.update(action=STATUS_UPLOADED, remote_validation=remote_check)
    result.pop("verification_error", None)
    _write_publication(receipt, result)
    # The download cache survives for later audits; only the local reference goes.
    shutil.rmtree(expected, ignore_errors=True)
    if progress:
        progress(f"固定 commit {revision} 验收通过")
    return result


def validate_remote(
    dataset_root: str | Path,
    repo_id: str,
    revision: str,
    *,
    hf_python: str | None,
    lerobot_python: str,
    cache_dir: str | Path,
    resume: bool = False,
) -> dict:
    """Clean-cache download, SHA-256 equality, and official LeRobot reload."""

    started = time.monotonic()
    validate_repo_id(repo_id)
    if not isinstance(revision, str) or not FULL_SHA_PATTERN.fullmatch(revision):
        raise RemoteValidationError(
            "remote verification requires an exact 40-character commit SHA"
        )
    manifest = build_canonical_manifest(dataset_root)
    cache = Path(cache_dir)
    if cache.exists() and (not cache.is_dir() or (not resume and any(cache.iterdir()))):
        raise RemoteValidationError(
            "fresh download requires an absent or empty cache directory"
        )
    if resume:
        marker = cache / ".vla_verification.json"
        identity = {
            "repo_id": repo_id,
            "revision": revision,
            "fingerprint": manifest["fingerprint"],
        }
        if marker.is_file():
            if json.loads(marker.read_text()) != identity:
                raise RemoteValidationError(
                    "verification cache belongs to another payload"
                )
        else:
            if cache.exists() and any(cache.iterdir()):
                raise RemoteValidationError("unowned verification cache is not empty")
            cache.mkdir(parents=True, exist_ok=True)
            _write_publication(marker, identity)
    downloaded = hf_call(
        "download",
        {"repo_id": repo_id, "revision": revision, "cache_dir": str(cache_dir)},
        hf_python,
    )
    snapshot = Path(downloaded["snapshot_path"])
    if not isinstance(downloaded.get("private"), bool):
        raise RemoteValidationError("downloaded repository visibility is unknown")
    if downloaded.get("resolved_sha") != revision:
        raise RemoteValidationError(
            "downloaded revision does not match pinned commit SHA"
        )

    mismatches = []
    for entry in manifest["files"]:
        remote = snapshot / entry["relative_path"]
        if not remote.is_file():
            mismatches.append(
                {"relative_path": entry["relative_path"], "error": "missing"}
            )
            continue
        data = remote.read_bytes()
        if (
            len(data) != entry["size_bytes"]
            or hashlib.sha256(data).hexdigest() != entry["sha256"]
        ):
            mismatches.append(
                {"relative_path": entry["relative_path"], "error": "hash_mismatch"}
            )
    if mismatches:
        raise RemoteValidationError(
            f"canonical file mismatches: {json.dumps(mismatches[:5])}"
        )

    lerobot_evidence = _official_reload(
        local_root=str(Path(dataset_root).resolve()),
        remote_root=str(snapshot),
        lerobot_python=lerobot_python,
        expected_tasks=manifest_tasks(dataset_root),
    )
    if not lerobot_evidence.get("reload_pass"):
        raise RemoteValidationError(
            f"official remote reload failed: {lerobot_evidence.get('errors')}"
        )
    return {
        "schema_name": "vla_hf_remote_validation",
        "schema_version": 1,
        "repo_id": repo_id,
        "revision": revision,
        "resolved_sha": downloaded["resolved_sha"],
        "private": downloaded["private"],
        "snapshot_path": str(snapshot),
        "source_export_fingerprint": _source_export_fingerprint(dataset_root),
        "local_fingerprint": manifest["fingerprint"],
        "canonical_file_mismatches": 0,
        "canonical_file_count": manifest["file_count"],
        "lerobot": lerobot_evidence,
        "wall_time_s": time.monotonic() - started,
    }


def manifest_tasks(dataset_root: str | Path) -> list[str]:
    return validate_dataset_root(dataset_root)["tasks"]


_VERIFICATION_COUNTER = ".verification_counter.json"


def _resolve_verification_mode(
    repo_id: str,
    baseline_cache: Path,
    verification_mode: str,
    full_audit_every_n: int,
) -> str:
    """Decide between a full fresh-download audit and a listing audit.

    "auto" runs a full fresh-download audit on the very first publish (to
    establish trust in the listing path against a real download) and then once
    every ``full_audit_every_n`` successful publishes; every other publish is
    verified through the zero-download LFS sha256 listing comparison.
    """

    if verification_mode not in {"auto", "full", "listing"}:
        raise ValueError(
            f"verification_mode must be auto/full/listing, got {verification_mode!r}"
        )
    if verification_mode in {"full", "listing"}:
        return verification_mode
    if full_audit_every_n < 1:
        raise ValueError("full_audit_every_n must be >= 1")
    counter_path = baseline_cache / _VERIFICATION_COUNTER
    try:
        count = int(json.loads(counter_path.read_text())["successful_publishes"])
    except (OSError, ValueError, KeyError, TypeError):
        count = 0
    # count == 0: first ever publish under the new scheme -> full audit.
    # Otherwise audit fully every N-th publish (count 5, 10, ... with N=5).
    return "full" if count == 0 or count % full_audit_every_n == 0 else "listing"


def _advance_verification_counter(
    baseline_cache: Path, revision: str | None = None
) -> None:
    counter_path = baseline_cache / _VERIFICATION_COUNTER
    try:
        counter = json.loads(counter_path.read_text())
        count = int(counter["successful_publishes"])
    except (OSError, ValueError, KeyError, TypeError):
        count = 0
        counter = {}
    verified = counter.get("verified_revisions", [])
    if revision is not None and revision in verified:
        return
    if revision is not None:
        verified.append(revision)
    counter_path.parent.mkdir(parents=True, exist_ok=True)
    _write_publication(
        counter_path,
        {
            "successful_publishes": count + 1,
            "verified_revisions": verified,
        },
    )


def validate_remote_listing(
    dataset_root: str | Path,
    repo_id: str,
    revision: str,
    *,
    hf_python: str | None,
) -> dict:
    """Zero-download remote audit via server-side content hashes.

    Byte-equality argument: every canonical LFS file is compared through the
    server-side sha256 that Hugging Face computes on upload, and every small
    non-LFS canonical file (meta/*.jsonl) is individually downloaded and
    hashed. Remote bytes are therefore proven identical to the local rebuilt
    tree, which has already passed validate_dataset_root, the canonical
    manifest build, and an official LeRobot reload. A periodic full
    fresh-download audit additionally re-proves the download channel itself.
    """

    started = time.monotonic()
    validate_repo_id(repo_id)
    if not isinstance(revision, str) or not FULL_SHA_PATTERN.fullmatch(revision):
        raise RemoteValidationError(
            "remote verification requires an exact 40-character commit SHA"
        )
    manifest = build_canonical_manifest(dataset_root)
    state = hf_call("repo_state", {"repo_id": repo_id, "revision": revision}, hf_python)
    if not isinstance(state.get("private"), bool):
        raise RemoteValidationError("remote repository visibility is unknown")
    if state.get("sha") != revision:
        raise RemoteValidationError(
            "remote listing revision does not match the pinned commit SHA"
        )
    remote = {file["path"]: file for file in state["files"]}
    local_paths = {entry["relative_path"] for entry in manifest["files"]}
    mismatches = []
    small_files = []
    for entry in manifest["files"]:
        item = remote.get(entry["relative_path"])
        if item is None:
            mismatches.append(
                {"relative_path": entry["relative_path"], "error": "missing"}
            )
            continue
        if item.get("lfs_sha256"):
            if (
                item["lfs_sha256"] != entry["sha256"]
                or item.get("size") != entry["size_bytes"]
            ):
                mismatches.append(
                    {"relative_path": entry["relative_path"], "error": "hash_mismatch"}
                )
        else:
            small_files.append(
                {
                    "path": entry["relative_path"],
                    "sha256": entry["sha256"],
                    "size": entry["size_bytes"],
                }
            )
    if mismatches:
        raise RemoteValidationError(
            f"canonical file mismatches: {json.dumps(mismatches[:5])}"
        )
    extra = set(remote) - local_paths - NON_CANONICAL_REMOTE_FILES
    if extra:
        raise RemoteValidationError(
            f"remote revision holds non-canonical files: {sorted(extra)[:5]}"
        )
    small_checked = {"checked": 0, "mismatches": []}
    if small_files:
        small_checked = hf_call(
            "verify_files",
            {"repo_id": repo_id, "revision": revision, "files": small_files},
            hf_python,
        )
        if small_checked.get("mismatches"):
            raise RemoteValidationError(
                f"small-file mismatches: {json.dumps(small_checked['mismatches'][:5])}"
            )
    summary = hf_call(
        "dataset_summary", {"repo_id": repo_id, "revision": revision}, hf_python
    )
    layout = validate_dataset_root(dataset_root)
    expected_counts = {
        "total_episodes": len(layout["provenance"]),
        "total_frames": sum(row["transition_count"] for row in layout["provenance"]),
        "total_videos": 2 * len(layout["provenance"]),
    }
    if summary.get("resolved_sha") != revision or any(
        type(summary.get(key)) is not int or summary[key] != value
        for key, value in expected_counts.items()
    ):
        raise RemoteValidationError("HF dataset summary differs from uploaded dataset")
    return {
        "schema_name": "vla_hf_remote_validation",
        "schema_version": 2,
        "mode": "listing",
        "repo_id": repo_id,
        "revision": revision,
        "resolved_sha": state.get("sha"),
        "private": state.get("private"),
        "lfs_files_verified": len(manifest["files"]) - len(small_files),
        "small_files_verified": small_checked.get("checked", 0),
        "remote_summary": summary,
        "canonical_file_mismatches": 0,
        "canonical_file_count": manifest["file_count"],
        "local_fingerprint": manifest["fingerprint"],
        "wall_time_s": time.monotonic() - started,
    }


def _source_export_fingerprint(dataset_root: str | Path) -> str | None:
    path = Path(dataset_root).parent / "export_summary.json"
    if not path.is_file():
        return None
    summary = json.loads(path.read_text())
    if summary.get("source_mode") != "DIRECT_D2_D3":
        return None
    value = summary.get("fingerprint")
    return (
        value
        if isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
        else None
    )


def _authenticated_repo_state(repo_id: str, hf_python: str | None) -> dict:
    try:
        state = hf_call("repo_state", {"repo_id": repo_id}, hf_python)
    except HFWorkerError as exc:
        if (
            "Auth" in exc.error_type
            or "Credential" in exc.error_type
            or "401" in exc.message
        ):
            raise AuthRequiredError(
                "Hugging Face authentication failed; run: hf auth login"
            ) from exc
        raise
    if state.get("exists") is not True:
        raise RemotePrivacyError(
            "HF publication requires an existing dataset repository"
        )
    if not isinstance(state.get("private"), bool):
        raise RemoteValidationError("remote repository visibility is unknown")
    if (
        not isinstance(state.get("files"), list)
        or not isinstance(state.get("sha"), str)
        or not FULL_SHA_PATTERN.fullmatch(state["sha"])
    ):
        raise RemoteValidationError("remote repository metadata is incomplete")
    return state


def _download_valid_baseline(
    state: dict,
    repo_id: str,
    hf_python: str | None,
    lerobot_python: str,
    work: Path,
    *,
    baseline_cache_dir: Path | None = None,
) -> tuple[Path | None, dict | None]:
    """Pin and validate the complete old dataset before any merge or upload."""

    paths = {file["path"] for file in state["files"]}
    managed = {path for path in paths if path.startswith(("meta/", "data/", "videos/"))}
    if not managed:
        unknown = paths - NON_CANONICAL_REMOTE_FILES
        if unknown:
            raise RemoteNotEmptyError(
                f"REMOTE REPOSITORY NOT EMPTY: {sorted(unknown)[:5]}"
            )
        return None, None
    if "meta/info.json" not in managed:
        raise InvalidDatasetRootError(
            "remote has managed files but no LeRobot info.json"
        )
    downloaded = hf_call(
        "download",
        {
            "repo_id": repo_id,
            "revision": state["sha"],
            "cache_dir": str(baseline_cache_dir or work / "baseline_cache"),
        },
        hf_python,
    )
    if downloaded.get("resolved_sha") != state["sha"] or not isinstance(
        downloaded.get("private"), bool
    ):
        raise RemoteValidationError(
            "baseline download is not pinned or repository visibility is unknown"
        )
    snapshot = Path(downloaded["snapshot_path"])
    layout = validate_dataset_root(snapshot)
    manifest = build_canonical_manifest(snapshot)
    canonical = {entry["relative_path"] for entry in manifest["files"]}
    known_meta = {
        "meta/info.json",
        "meta/tasks.jsonl",
        "meta/episodes.jsonl",
        "meta/episodes_stats.jsonl",
        "meta/source_provenance.jsonl",
    }
    unknown = paths - canonical - NON_CANONICAL_REMOTE_FILES
    unknown |= {
        path
        for path in canonical
        if path.startswith("meta/") and path not in known_meta
    }
    if unknown:
        raise RemoteNotEmptyError(f"REMOTE REPOSITORY NOT EMPTY: {sorted(unknown)[:5]}")
    if not canonical <= paths:
        raise RemoteValidationError(
            "baseline file listing differs from pinned snapshot"
        )
    reload = _official_reload(
        local_root=str(snapshot),
        remote_root=str(snapshot),
        lerobot_python=lerobot_python,
        expected_tasks=layout["tasks"],
    )
    if not reload.get("reload_pass"):
        raise RemoteValidationError(
            f"baseline official LeRobot reload failed: {reload.get('errors')}"
        )
    return snapshot, manifest


def _account(hf_python: str | None) -> str | None:
    try:
        return hf_call("whoami", {}, hf_python).get("account")
    except HFWorkerError:
        return None


_RELOAD_SCRIPT = r"""
import hashlib
import json
import numpy as np
from pathlib import Path

request = json.loads(input())
local_root = request["local_root"]
remote_root = request["remote_root"]
expected_tasks = request["expected_tasks"]

evidence = {"reload_pass": False, "errors": []}

def fail(message):
    evidence["errors"].append(message)
    print(json.dumps(evidence))
    raise SystemExit(0)

try:
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    remote = LeRobotDataset("local/d7-remote", root=remote_root)
    local = LeRobotDataset("local/d6-local", root=local_root)
    info = remote.meta.info
    if str(info.get("codebase_version")) != "v2.1":
        fail(f"codebase {info.get('codebase_version')!r}")
    for key in ("observation.state", "action"):
        feature = remote.features[key]
        if feature["dtype"] != "float32" or list(feature["shape"]) != [17]:
            fail(f"feature {key} is {feature['dtype']} {feature['shape']}")
    camera_shapes = {}
    for key in ("observation.images.head", "observation.images.wrist"):
        feature = remote.features[key]
        shape = list(feature["shape"])
        if feature["dtype"] != "video" or len(shape) != 3 or shape[2] != 3:
            fail(f"invalid RGB camera feature {key}")
        if local.features[key] != feature:
            fail(f"camera feature {key} differs")
        camera_shapes[key] = shape
    tasks = [
        json.loads(line)["task"]
        for line in Path(remote_root, "meta/tasks.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if tasks != expected_tasks:
        fail(f"remote tasks {tasks}")
    provenance = [
        json.loads(line)
        for line in Path(remote_root, "meta/source_provenance.jsonl").read_text().splitlines()
        if line.strip()
    ]
    local_provenance = [
        json.loads(line)
        for line in Path(local_root, "meta/source_provenance.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if provenance != local_provenance or len(provenance) != remote.num_episodes:
        fail("source provenance differs or episode count mismatches")
    for row in provenance:
        task = row["task_instruction"]
        if row["task_instruction_sha256"] != hashlib.sha256(task.encode("utf-8")).hexdigest():
            fail("source task hash mismatch")
        if row["source_end_index"] - row["source_start_index"] != row["transition_count"]:
            fail("source episode range mismatch")
    if remote.num_episodes != local.num_episodes:
        fail(f"episode count {remote.num_episodes} != {local.num_episodes}")
    if remote.num_frames != local.num_frames:
        fail(f"frame count {remote.num_frames} != {local.num_frames}")
    lengths = [
        int(remote.episode_data_index["to"][i] - remote.episode_data_index["from"][i])
        for i in range(remote.num_episodes)
    ]
    state_remote = np.stack(remote.hf_dataset["observation.state"])
    action_remote = np.stack(remote.hf_dataset["action"])
    state_local = np.stack(local.hf_dataset["observation.state"])
    action_local = np.stack(local.hf_dataset["action"])
    if "expert_action_mask" in local.features:
        if "expert_action_mask" not in remote.features:
            fail("remote dataset lacks the expert mask feature")
        mask_remote = np.stack(remote.hf_dataset["expert_action_mask"])
        mask_local = np.stack(local.hf_dataset["expert_action_mask"])
        if (
            mask_remote.dtype != np.bool_
            or mask_remote.shape != mask_local.shape
            or not np.array_equal(mask_remote, mask_local)
        ):
            fail("remote expert masks differ from local")
    if state_remote.dtype != np.float32 or action_remote.dtype != np.float32:
        fail("remote arrays are not float32")
    if state_remote.shape != (remote.num_frames, 17) or action_remote.shape != (remote.num_frames, 17):
        fail("remote state/action shape mismatch")
    if lengths != [row["transition_count"] for row in provenance]:
        fail("source range lengths differ from LeRobot episodes")
    for episode_index, row in enumerate(provenance):
        start = int(remote.episode_data_index["from"][episode_index])
        stop = int(remote.episode_data_index["to"][episode_index])
        task_indices = remote.hf_dataset.select(range(start, stop))["task_index"]
        if any(remote.meta.tasks[int(index)] != row["task_instruction"] for index in task_indices):
            fail(f"episode {episode_index} task differs from source provenance")
    if not np.array_equal(state_remote, state_local):
        fail("state arrays differ between local and remote")
    if not np.array_equal(action_remote, action_local):
        fail("action arrays differ between local and remote")
    import av
    for episode_index in range(remote.num_episodes):
        parquet_rows = lengths[episode_index]
        for camera in ("head", "wrist"):
            matches = sorted(
                Path(remote_root, "videos").rglob(
                    f"observation.images.{camera}/episode_{episode_index:06d}.mp4"
                )
            )
            if len(matches) != 1:
                fail(f"expected one {camera} MP4 for episode {episode_index}")
            with av.open(str(matches[0])) as container:
                frames = container.streams.video[0].frames
            if frames != parquet_rows:
                fail(
                    f"episode {episode_index}:{camera} frames {frames} != rows "
                    f"{parquet_rows}"
                )
    evidence.update(
        reload_pass=True,
        episodes=remote.num_episodes,
        frames=remote.num_frames,
        episode_lengths=lengths,
        fps=remote.fps,
        tasks=tasks,
        task_hashes=[row["task_instruction_sha256"] for row in provenance],
        source_ranges=[
            [row["source_episode_id"], row["source_start_index"], row["source_end_index"]]
            for row in provenance
        ],
        expert_training_statuses=[row.get("expert_training_status") for row in provenance],
        camera_shapes=camera_shapes,
        state_shape=list(state_remote.shape),
        action_shape=list(action_remote.shape),
        state_action_bitwise_equal=True,
    )
except Exception as exc:  # noqa: BLE001
    fail(f"{type(exc).__name__}: {exc}")
print(json.dumps(evidence))
"""


def _official_reload(
    *, local_root: str, remote_root: str, lerobot_python: str, expected_tasks: list[str]
) -> dict:
    request = json.dumps(
        {
            "local_root": local_root,
            "remote_root": remote_root,
            "expected_tasks": expected_tasks,
        }
    )
    with tempfile.TemporaryDirectory(prefix="vla_lerobot_reload_cache_") as cache:
        environment = os.environ.copy()
        environment["HF_DATASETS_CACHE"] = cache
        completed = subprocess.run(
            [lerobot_python, "-c", _RELOAD_SCRIPT],
            input=request,
            capture_output=True,
            text=True,
            check=False,
            timeout=1800,
            env=environment,
        )
    lines = [line for line in completed.stdout.strip().splitlines() if line.strip()]
    if not lines:
        return {
            "reload_pass": False,
            "errors": [f"reload worker failed: {completed.stderr[-300:]}"],
        }
    return json.loads(lines[-1])
