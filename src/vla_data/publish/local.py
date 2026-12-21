"""Local dataset-root validation and canonical SHA-256 manifest construction."""

from __future__ import annotations

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vla_data.contracts import source_contract as contract

CANONICAL_PARQUET = "**/*.parquet"
CANONICAL_MP4 = "**/*.mp4"
METADATA_DIR = "meta"

REPO_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")

# HF-managed files that are not part of the canonical training payload.
NON_CANONICAL_REMOTE_FILES = frozenset({".gitattributes", "README.md"})
CAMERA_FEATURES = ("observation.images.head", "observation.images.wrist")
# A real-robot DAgger dataset stores, per frame, which joints the human drove.
MASK_FEATURE = "expert_action_mask"
HAND_ONLY_CONTRACT = "hand_only_v1"


class InvalidRepoIdError(ValueError):
    """Malformed Hugging Face repo id."""


class InvalidDatasetRootError(ValueError):
    """The folder is not a validated LeRobot v2.1 canonical dataset root."""


def validate_repo_id(repo_id: str) -> str:
    """Validate ``owner/name`` form without touching the network."""

    if not isinstance(repo_id, str) or not REPO_ID_PATTERN.fullmatch(repo_id.strip()):
        raise InvalidRepoIdError(f"repo id must look like owner/name, got {repo_id!r}")
    return repo_id.strip()


def _validate_takeover_rows(rows: list[dict], *, actual_lengths: list[int | None] | None = None) -> None:
    """What every hand-takeover row of a dataset must say: the source contract, all of it, the same text
    the curator and the trainer keep (``vla_data.contracts.source_contract``). A local dataset needs no trip
    to the Hub to be told from a published one, and from a test stand-in."""
    if not rows:
        return
    problems = contract.dataset_problems(rows, actual_lengths=actual_lengths)
    if problems:
        raise InvalidDatasetRootError(f"{HAND_ONLY_CONTRACT} rows: " + "; ".join(problems))


def _validate_source_identity(rows: list[dict]) -> None:
    """What the rows of every dataset must add up to, demonstrations included: a run id that is the row's
    own where it states one, a stored source run key that is the key of the row's own source fields, no two
    rows taking the same rows of one RAW episode, and no test stand-in. A row whose source was changed after
    it was published, without its key, is refused here. A demonstration published before runs were named
    states no run id and no RAW digest; it is judged on what it states."""
    problems, seen, ranges = [], {}, {}
    for index, row in enumerate(rows):
        problems += contract.stand_in_problems(row)
        run = row.get("export_run_id")
        if run is not None:
            if not isinstance(run, str) or not run.strip():
                problems.append(f"row {index}: export_run_id is empty")
            elif run in seen:
                problems.append(f"rows {seen[run]} and {index} must have distinct export run ids")
            seen.setdefault(run, index)
        stored = row.get("source_run_key")
        computed = contract.computed_source_run_key(row)
        if stored is not None and (
            not contract.is_sha256(stored) or (computed is not None and stored != computed)
        ):
            problems.append(f"row {index}: source_run_key differs from what the row's source fields add up to")
        digest = row.get("source_raw_sha256")
        start, end = row.get("source_start_index"), row.get("source_end_index")
        if contract.is_sha256(digest) and isinstance(start, int) and isinstance(end, int):
            for other, begin, stop in ranges.get(digest, []):
                if start < stop and begin < end:
                    problems.append(f"rows {other} and {index} must not cover the same rows of one RAW episode")
            ranges.setdefault(digest, []).append((index, start, end))
    if problems:
        raise InvalidDatasetRootError("; ".join(problems))


def _episode_lengths(root: Path) -> dict | None:
    """The row count of each LeRobot episode, by episode index, or None when the dataset does not say."""
    path = root / METADATA_DIR / "episodes.jsonl"
    if not path.is_file():
        return None
    lengths = {}
    for line in path.read_text().splitlines():
        if line.strip():
            episode = json.loads(line)
            lengths[episode.get("episode_index")] = episode.get("length")
    return lengths




def validate_dataset_root(dataset_root: str | Path) -> dict:
    """Validate the canonical LeRobot layout and 17D float32 contract."""

    root = Path(dataset_root)
    if not root.is_dir():
        raise InvalidDatasetRootError(f"dataset root is not a directory: {root}")

    info_path = root / METADATA_DIR / "info.json"
    if not info_path.is_file():
        raise InvalidDatasetRootError(f"missing {METADATA_DIR}/info.json under {root}")
    info = json.loads(info_path.read_text())
    if str(info.get("codebase_version")) != "v2.1":
        raise InvalidDatasetRootError(
            f"expected LeRobot codebase_version v2.1, got {info.get('codebase_version')!r}"
        )
    features = info.get("features", {})
    for key in ("observation.state", "action"):
        feature = features.get(key)
        if not isinstance(feature, dict):
            raise InvalidDatasetRootError(f"missing feature {key}")
        if feature.get("dtype") != "float32" or list(feature.get("shape", [])) != [17]:
            raise InvalidDatasetRootError(
                f"feature {key} must be float32 [17], got {feature.get('dtype')} "
                f"{feature.get('shape')}"
            )
    for key in CAMERA_FEATURES:
        feature = features.get(key)
        shape = feature.get("shape") if isinstance(feature, dict) else None
        if (
            not isinstance(feature, dict)
            or feature.get("dtype") != "video"
            or not isinstance(shape, list)
            or len(shape) != 3
            or any(
                isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in shape
            )
            or shape[2] != 3
        ):
            raise InvalidDatasetRootError(f"missing or invalid RGB video feature {key}")

    mask_feature = features.get(MASK_FEATURE)
    if mask_feature is not None and (
        not isinstance(mask_feature, dict)
        or mask_feature.get("dtype") != "bool"
        or list(mask_feature.get("shape", [])) != [17]
    ):
        raise InvalidDatasetRootError(
            f"feature {MASK_FEATURE} must be bool [17], got "
            f"{mask_feature.get('dtype') if isinstance(mask_feature, dict) else None} "
            f"{mask_feature.get('shape') if isinstance(mask_feature, dict) else None}"
        )

    tasks_path = root / METADATA_DIR / "tasks.jsonl"
    if not tasks_path.is_file():
        raise InvalidDatasetRootError(f"missing {METADATA_DIR}/tasks.jsonl")
    tasks = [
        json.loads(line)["task"]
        for line in tasks_path.read_text().splitlines()
        if line.strip()
    ]
    if not tasks or not all(isinstance(task, str) and task for task in tasks):
        raise InvalidDatasetRootError("tasks.jsonl must contain at least one task")

    provenance_path = root / METADATA_DIR / "source_provenance.jsonl"
    if not provenance_path.is_file():
        raise InvalidDatasetRootError(f"missing {METADATA_DIR}/source_provenance.jsonl")
    provenance = [
        json.loads(line)
        for line in provenance_path.read_text().splitlines()
        if line.strip()
    ]
    if not provenance:
        raise InvalidDatasetRootError("source provenance must not be empty")
    required = {
        "source_episode_id",
        "source_start_index",
        "source_end_index",
        "transition_count",
        "task_instruction",
        "task_instruction_sha256",
    }
    for row in provenance:
        if not isinstance(row, dict) or not required <= row.keys():
            raise InvalidDatasetRootError("source provenance fields are incomplete")
        task = row["task_instruction"]
        start, end = row["source_start_index"], row["source_end_index"]
        if not isinstance(task, str) or not task.strip():
            raise InvalidDatasetRootError("source task instruction is empty")
        if (
            row["task_instruction_sha256"]
            != hashlib.sha256(task.encode("utf-8")).hexdigest()
        ):
            raise InvalidDatasetRootError("source task instruction hash mismatch")
        if (
            isinstance(start, bool)
            or not isinstance(start, int)
            or isinstance(end, bool)
            or not isinstance(end, int)
            or start < 0
            or end <= start
            or end - start != row["transition_count"]
        ):
            raise InvalidDatasetRootError("invalid source provenance row range")

    # A dataset carries the expert mask on every episode or on none: hand-only takeovers are
    # the only labelled source, and a mask without that provenance cannot be trusted.
    labelled = sum(
        row.get("label_contract") == HAND_ONLY_CONTRACT for row in provenance
    )
    if mask_feature is None and labelled:
        raise InvalidDatasetRootError(
            f"{HAND_ONLY_CONTRACT} source rows need the {MASK_FEATURE} feature"
        )
    if mask_feature is not None and labelled != len(provenance):
        raise InvalidDatasetRootError(
            f"a dataset with {MASK_FEATURE} must consist of {HAND_ONLY_CONTRACT} takeovers only"
        )
    takeovers = [row for row in provenance if row.get("label_contract") == HAND_ONLY_CONTRACT]
    # A takeover row's range must be as long as the episode it became, read from the dataset's own episode list.
    lengths = _episode_lengths(root)
    _validate_takeover_rows(
        takeovers,
        actual_lengths=None if lengths is None else [lengths.get(row.get("lerobot_episode_index")) for row in takeovers],
    )
    _validate_source_identity(provenance)

    parquet_files = sorted(root.glob(f"data/{CANONICAL_PARQUET}"))
    if not parquet_files:
        raise InvalidDatasetRootError("no Parquet episodes under data/")
    video_files = sorted(root.glob(f"videos/{CANONICAL_MP4}"))
    if not video_files or len(video_files) != 2 * len(parquet_files):
        raise InvalidDatasetRootError(
            "every derived episode needs exactly one head and one wrist MP4"
        )
    if len(provenance) != len(parquet_files):
        raise InvalidDatasetRootError(
            "source provenance row count must equal LeRobot episode count"
        )
    if {row["task_instruction"] for row in provenance} != set(tasks):
        raise InvalidDatasetRootError(
            "source provenance tasks differ from LeRobot tasks"
        )
    for episode_index in range(len(parquet_files)):
        for key in CAMERA_FEATURES:
            matches = list(
                root.glob(f"videos/**/{key}/episode_{episode_index:06d}.mp4")
            )
            if len(matches) != 1:
                raise InvalidDatasetRootError(
                    f"expected one {key} MP4 for episode {episode_index}"
                )
    return {
        "episodes": len(parquet_files),
        "tasks": tasks,
        "provenance": provenance,
        "fps": info.get("fps"),
        "info": info,
        "expert_training_statuses": sorted(
            {str(row.get("expert_training_status")) for row in provenance}
        ),
        "expert_mask": mask_feature is not None,
    }


def _sha256_file(path: Path) -> tuple[int, str]:
    """Streamed file digest; never loads a canonical artifact into memory."""

    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
            size += len(chunk)
    return size, digest.hexdigest()


def build_canonical_manifest(dataset_root: str | Path) -> dict:
    """Deterministic SHA-256 manifest over the canonical training payload."""

    root = Path(dataset_root)
    paths = sorted(
        [
            *(root / METADATA_DIR).rglob("*"),
            *root.glob(f"data/{CANONICAL_PARQUET}"),
            *root.glob(f"videos/{CANONICAL_MP4}"),
        ],
        key=lambda p: p.relative_to(root).as_posix(),
    )
    files = [path for path in paths if path.is_file()]
    if not files:
        raise InvalidDatasetRootError(f"no canonical files found under {root}")
    # hashlib releases the GIL on large buffers, so a small bounded thread pool
    # overlaps digest CPU with NVMe reads; 4 is the measured plateau. Order is
    # fixed by the sorted path list (map preserves input order), so the
    # manifest is byte-identical to the previous serial implementation.
    with ThreadPoolExecutor(max_workers=4) as pool:
        digests = list(pool.map(_sha256_file, files))
    entries = [
        {
            "relative_path": path.relative_to(root).as_posix(),
            "size_bytes": size,
            "sha256": sha256,
        }
        for path, (size, sha256) in zip(files, digests, strict=True)
    ]
    fingerprint = hashlib.sha256(
        json.dumps(entries, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return {
        "schema_name": "vla_hf_publish_manifest",
        "schema_version": 1,
        "dataset_root": str(root.resolve()),
        "files": entries,
        "file_count": len(entries),
        "total_bytes": sum(entry["size_bytes"] for entry in entries),
        "fingerprint": fingerprint,
    }


def build_readme(tasks: list[str], fps: object, *, masked: bool = False) -> str:
    """Minimal production dataset card; never a training feature."""

    mask_note = (
        "Each frame also carries `expert_action_mask` (bool[17]): True where the human drove "
        "that joint during a hand takeover while the policy kept the arm. The arm is never "
        "labelled. Train on these rows with the mask, never as plain demonstrations.\n\n"
        if masked
        else ""
    )
    return (
        "---\n"
        f"tags:\n- lerobot\n- robotics\nfps: {fps}\n---\n\n"
        "# HeymanDex RM65B + SG100 VLA Dataset\n\n"
        "Status: TRAINING_DATASET\n\n"
        "Cumulative dataset: each clean rollout is one separate episode, even when "
        "tasks repeat. Physical storage: measured 17D state, effective 17D action, "
        "head RGB, wrist RGB, and exact collection-time task instructions.\n\n"
        f"{mask_note}"
        f"Tasks: {tasks}\n"
    )
