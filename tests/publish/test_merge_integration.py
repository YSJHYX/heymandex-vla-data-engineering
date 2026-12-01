"""Official LeRobot writer regression for overlapping standalone chunk paths."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile

import numpy as np
import pytest
from PIL import Image

from tests.export.test_mainline import _tree
from vla_data.export import export_lerobot
from vla_data.export.camera_transform import camera_export_transform_contract
from vla_data.publish import validate_dataset_root
from vla_data.publish.merge import (
    _source_key,
    plan_logical_merge,
    rebuild_logical_dataset,
)
from vla_data.publish.publisher import _official_reload
from vla_data.publish.task_normalization import ORIGINAL, PUBLISHED, RULE, task_hash

# The shared curated fixture uses flat frames whose 180-degree rotation is
# pixel-identical, so migration regressions replace them with asymmetric
# gradients before exporting legacy baselines.
_DECODE_ANCHORS_SCRIPT = """
import json, sys
import av
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

request = json.load(sys.stdin)

def anchors(spec):
    dataset = LeRobotDataset("local/decode", root=spec["root"])
    path = dataset.root / dataset.meta.get_video_file_path(
        spec["episode_index"], spec["key"]
    )
    frames = []
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
    picks = sorted({0, len(frames) // 2, len(frames) - 1})
    return {"length": len(frames), "pixels": [frames[i].tolist() for i in picks]}

print(json.dumps([anchors(spec) for spec in request["specs"]]))
"""


def _asymmetric_frame(offset: int) -> np.ndarray:
    gradient = np.add.outer(np.arange(96), np.arange(128))
    image = np.zeros((96, 128, 3), dtype=np.uint8)
    image[..., 0] = gradient
    image[..., 1] = 255 - gradient
    image[..., 2] = (gradient + offset) % 256
    return image


def _mae(left, right) -> float:
    return float(
        np.mean(np.abs(np.asarray(left, np.float32) - np.asarray(right, np.float32)))
    )


def _decode_anchors(interpreter: str, specs) -> list[dict]:
    request = json.dumps(
        {
            "specs": [
                {"root": str(root), "episode_index": index, "key": key}
                for root, index, key in specs
            ]
        }
    )
    with tempfile.TemporaryDirectory(prefix="vla_decode_cache_") as cache:
        environment = dict(os.environ)
        environment["HF_DATASETS_CACHE"] = cache
        completed = subprocess.run(
            [interpreter, "-c", _DECODE_ANCHORS_SCRIPT],
            input=request,
            capture_output=True,
            text=True,
            check=True,
            timeout=600,
            env=environment,
        )
    lines = [line for line in completed.stdout.strip().splitlines() if line.strip()]
    return json.loads(lines[-1])


@pytest.mark.parametrize("corrected_baseline", [False, True])
@pytest.mark.parametrize("exclude_first", [False, True], ids=["normal", "excluded"])
def test_motor_punctuation_publication_preserves_sources_and_deduplication(
    curated_v1_episode, tmp_path, corrected_baseline, exclude_first
):
    interpreter = os.environ.get("VLA_LEROBOT_PYTHON")
    if not interpreter:
        pytest.skip("set VLA_LEROBOT_PYTHON for official v2.1 merge integration")
    datasets = []
    for label in ["old", "new"]:
        curated, quality, _ = _tree(curated_v1_episode, tmp_path / label, count=1)
        for ep in curated.iterdir():
            metadata_path = ep / "metadata.json"
            metadata = json.loads(metadata_path.read_text())
            raw = ep / "identity.npz"
            raw.write_bytes(label.encode())
            metadata.update(language_instruction=ORIGINAL, source_episode_path=str(raw))
            metadata_path.write_text(json.dumps(metadata))
        output = tmp_path / (label + "_export")
        assert (
            export_lerobot(
                None,
                output,
                curated_root=curated,
                quality_root=quality,
                lerobot_python=interpreter,
            )["status"]
            == "BUILT"
        )
        datasets.append(output / "train")
    baseline, incoming = datasets
    read_rows = lambda p: [json.loads(line) for line in p.read_text().splitlines()]
    baseline_rows = read_rows(baseline / "meta/source_provenance.jsonl")
    old_keys = []
    for row in baseline_rows:
        key, raw_hash, kind, original_hash = _source_key(row)
        old_keys.append(key)
        row.update(
            source_run_key=key,
            source_raw_sha256=raw_hash,
            source_raw_kind=kind,
            source_original_task_sha256=original_hash,
        )
        if corrected_baseline:
            row.update(
                task_instruction=PUBLISHED, task_instruction_sha256=task_hash(PUBLISHED)
            )
    (baseline / "meta/source_provenance.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in baseline_rows)
    )
    if corrected_baseline:
        for name in ["tasks.jsonl", "episodes.jsonl"]:
            p = baseline / "meta" / name
            p.write_text(p.read_text().replace(ORIGINAL + '"', PUBLISHED + '"'))
    excluded_key = None
    if exclude_first:
        excluded_key = _source_key(
            read_rows(incoming / "meta/source_provenance.jsonl")[0]
        )[0]
        p = baseline / "meta/info.json"
        info = json.loads(p.read_text())
        info["published_source_run_keys"] = old_keys + [excluded_key]
        p.write_text(json.dumps(info))
    original_files = {
        p: hashlib.sha256(p.read_bytes()).hexdigest()
        for dataset in datasets
        for p in dataset.rglob("*")
        if p.is_file()
    }
    plan = plan_logical_merge(
        incoming,
        baseline,
        baseline_revision="a" * 40,
        source_export_fingerprint="b" * 64,
    )
    assert plan["excluded_count"] == int(exclude_first)
    rebuilt = tmp_path / "rebuilt_motor"
    evidence = rebuild_logical_dataset(
        incoming, baseline, plan, rebuilt, lerobot_python=interpreter
    )
    assert evidence["tasks"] == [PUBLISHED]
    assert evidence["task_normalized_parquet_episodes"] == (
        []
        if corrected_baseline
        else list(range(len(old_keys), len(plan["provenance"])))
    )
    rows = read_rows(rebuilt / "meta/source_provenance.jsonl")
    assert [r["source_run_key"] for r in rows[: len(old_keys)]] == old_keys
    assert all(r["task_instruction"] == PUBLISHED for r in rows)
    assert all(r["task_normalization"]["rule"] == RULE for r in rows)
    assert all(_source_key(r)[0] == r["source_run_key"] for r in rows)
    if exclude_first:
        assert excluded_key not in {r["source_run_key"] for r in rows}
        info = json.loads((rebuilt / "meta/info.json").read_text())
        assert info["excluded_source_runs"][0]["source_run_key"] == excluded_key
        assert excluded_key in info["published_source_run_keys"]
    assert json.loads((rebuilt / "meta/info.json").read_text())["total_tasks"] == 1
    assert all(
        r["tasks"] == [PUBLISHED] for r in read_rows(rebuilt / "meta/episodes.jsonl")
    )
    for row in read_rows(rebuilt / "meta/episodes_stats.jsonl"):
        assert row["stats"]["task_index"]["min"] == [0]
        assert row["stats"]["task_index"]["max"] == [0]
    duplicate = plan_logical_merge(
        incoming,
        rebuilt,
        baseline_revision="c" * 40,
        source_export_fingerprint="b" * 64,
    )
    assert duplicate["to_append"] == 0
    assert duplicate["already_present"] == len(plan["append_indices"])
    assert duplicate["excluded_count"] == int(exclude_first)
    for p in (baseline / "videos").rglob("*.mp4"):
        assert p.read_bytes() == (rebuilt / p.relative_to(baseline)).read_bytes()
    assert all(
        hashlib.sha256(p.read_bytes()).hexdigest() == digest
        for p, digest in original_files.items()
    )
    reload = _official_reload(
        local_root=str(rebuilt),
        remote_root=str(rebuilt),
        lerobot_python=interpreter,
        expected_tasks=[PUBLISHED],
    )
    assert reload["reload_pass"], reload["errors"]


def test_official_logical_rebuild_preserves_chunk_zero_episodes(
    curated_v1_episode, tmp_path
) -> None:
    interpreter = os.environ.get("VLA_LEROBOT_PYTHON")
    if not interpreter:
        pytest.skip("set VLA_LEROBOT_PYTHON for official v2.1 merge integration")
    old_curated, old_quality, _ = _tree(
        curated_v1_episode, tmp_path / "old_source", count=3
    )
    new_curated, new_quality, _ = _tree(
        curated_v1_episode, tmp_path / "new_source", count=1
    )
    # These are test-only RAW identity files, distinct from production fixtures.
    for label, curated in (("old", old_curated), ("new", new_curated)):
        for episode in sorted(curated.iterdir()):
            raw = episode / "test_raw_identity.npz"
            raw.write_bytes(f"{label}:{episode.name}".encode())
            metadata_path = episode / "metadata.json"
            metadata = json.loads(metadata_path.read_text())
            metadata["source_episode_path"] = str(raw)
            metadata_path.write_text(json.dumps(metadata))
    baseline_export = tmp_path / "baseline_export"
    incoming_export = tmp_path / "incoming_export"
    for output, curated, quality in (
        (baseline_export, old_curated, old_quality),
        (incoming_export, new_curated, new_quality),
    ):
        assert (
            export_lerobot(
                None,
                output,
                curated_root=curated,
                quality_root=quality,
                lerobot_python=interpreter,
            )["status"]
            == "BUILT"
        )
    baseline = baseline_export / "train"
    incoming = incoming_export / "train"
    assert (baseline / "data/chunk-000/episode_000000.parquet").is_file()
    assert (incoming / "data/chunk-000/episode_000000.parquet").is_file()
    old_rows = [
        json.loads(line)
        for line in (baseline / "meta/source_provenance.jsonl").read_text().splitlines()
    ]
    new_rows = [
        json.loads(line)
        for line in (incoming / "meta/source_provenance.jsonl").read_text().splitlines()
    ]
    assert len(old_rows) == 4
    assert len(new_rows) == 2
    plan = plan_logical_merge(
        incoming,
        baseline,
        baseline_revision="a" * 40,
        source_export_fingerprint="b" * 64,
    )
    assert (plan["baseline_episodes"], plan["to_append"], plan["merged_episodes"]) == (
        4,
        2,
        6,
    )
    assert plan["requires_camera_transform_migration"] is False
    assert plan["already_present"] == 0
    assert len({row["source_run_key"] for row in plan["provenance"]}) == 6
    rebuilt = tmp_path / "rebuilt"
    evidence = rebuild_logical_dataset(
        incoming, baseline, plan, rebuilt, lerobot_python=interpreter
    )
    assert evidence["official_reload"] == "PASS"
    assert evidence["episode_lengths"] == [1, 1, 3, 3, 1, 1]
    assert evidence["frames"] == 10
    stats_rows = [
        json.loads(line)
        for line in (rebuilt / "meta/episodes_stats.jsonl").read_text().splitlines()
    ]
    offset = 0
    for index, (row, length) in enumerate(
        zip(stats_rows, evidence["episode_lengths"], strict=True)
    ):
        assert row["stats"]["episode_index"]["min"] == [index]
        assert row["stats"]["episode_index"]["max"] == [index]
        assert row["stats"]["index"]["min"] == [offset]
        assert row["stats"]["index"]["max"] == [offset + length - 1]
        offset += length
    assert validate_dataset_root(rebuilt)["episodes"] == 6
    # Incremental assembly: unchanged baseline episodes are byte-carried, so
    # their MP4s (and therefore their LFS hashes) survive the merge untouched
    # and the upload/audit cost stays proportional to the appended batch.
    assert evidence["byte_carried_episodes"] == 4
    for camera in ("observation.images.head", "observation.images.wrist"):
        for episode_index in range(4):
            carried = (
                baseline
                / "videos"
                / f"chunk-000/{camera}/episode_{episode_index:06d}.mp4"
            ).read_bytes()
            merged = (
                rebuilt
                / "videos"
                / f"chunk-000/{camera}/episode_{episode_index:06d}.mp4"
            ).read_bytes()
            assert carried == merged
    reload = _official_reload(
        local_root=str(rebuilt),
        remote_root=str(rebuilt),
        lerobot_python=interpreter,
        expected_tasks=[old_rows[0]["task_instruction"]],
    )
    assert reload["reload_pass"], reload["errors"]
    assert reload["episode_lengths"] == [1, 1, 3, 3, 1, 1]


def test_legacy_multi_episode_baseline_migrates_once(
    curated_v1_episode, tmp_path
) -> None:
    interpreter = os.environ.get("VLA_LEROBOT_PYTHON")
    if not interpreter:
        pytest.skip("set VLA_LEROBOT_PYTHON for official v2.1 merge integration")
    old_curated, old_quality, _ = _tree(
        curated_v1_episode, tmp_path / "old_source", count=2
    )
    new_curated, new_quality, _ = _tree(
        curated_v1_episode, tmp_path / "new_source", count=1
    )
    newer_curated, newer_quality, _ = _tree(
        curated_v1_episode, tmp_path / "newer_source", count=1
    )
    for label, curated in (
        ("old", old_curated),
        ("new", new_curated),
        ("newer", newer_curated),
    ):
        for episode in sorted(curated.iterdir()):
            raw = episode / "test_raw_identity.npz"
            raw.write_bytes(f"{label}:{episode.name}".encode())
            metadata_path = episode / "metadata.json"
            metadata = json.loads(metadata_path.read_text())
            metadata["source_episode_path"] = str(raw)
            metadata_path.write_text(json.dumps(metadata))
    # Asymmetric media makes an applied (or skipped) 180-degree wrist rotation
    # measurable in the encoded MP4s instead of being pixel-invisible.
    for offset, camera in ((17, "head"), (83, "right_wrist")):
        for episode in sorted(old_curated.iterdir()):
            directory = episode / "media" / camera / "rgb"
            for index, path in enumerate(sorted(directory.glob("*.jpg"))):
                Image.fromarray(_asymmetric_frame(offset + index * 29)).save(path)
    baseline_export = tmp_path / "baseline_export"
    incoming_export = tmp_path / "incoming_export"
    newer_export = tmp_path / "newer_export"
    for output, curated, quality in (
        (baseline_export, old_curated, old_quality),
        (incoming_export, new_curated, new_quality),
        (newer_export, newer_curated, newer_quality),
    ):
        assert (
            export_lerobot(
                None,
                output,
                curated_root=curated,
                quality_root=quality,
                lerobot_python=interpreter,
            )["status"]
            == "BUILT"
        )
    baseline = baseline_export / "train"
    incoming = incoming_export / "train"
    newer_incoming = newer_export / "train"
    newer_incoming_rows = [
        json.loads(line)
        for line in (newer_incoming / "meta/source_provenance.jsonl")
        .read_text()
        .splitlines()
    ]
    provenance_path = baseline / "meta/source_provenance.jsonl"
    legacy_rows = [
        json.loads(line) for line in provenance_path.read_text().splitlines()
    ]
    for row in legacy_rows:
        row.pop("camera_transforms")
    provenance_path.write_text("".join(json.dumps(row) + "\n" for row in legacy_rows))

    plan = plan_logical_merge(
        incoming,
        baseline,
        baseline_revision="a" * 40,
        source_export_fingerprint="b" * 64,
        legacy_camera_baseline_revisions=("a" * 40,),
    )
    assert plan["requires_camera_transform_migration"] is True
    assert plan["baseline_wrist_rotation_indices"] == list(
        range(plan["baseline_episodes"])
    )
    rebuilt = tmp_path / "migrated"
    evidence = rebuild_logical_dataset(
        incoming, baseline, plan, rebuilt, lerobot_python=interpreter
    )
    assert evidence["official_reload"] == "PASS"
    assert evidence["migrated_baseline_episodes"] == plan["baseline_episodes"]
    migrated_rows = [
        json.loads(line)
        for line in (rebuilt / "meta/source_provenance.jsonl").read_text().splitlines()
    ]
    assert all(
        row["camera_transforms"] == camera_export_transform_contract()
        for row in migrated_rows
    )

    # The migrated output becomes the next baseline and is physically rebuilt
    # again with a fresh incoming batch.
    second_plan = plan_logical_merge(
        newer_incoming,
        rebuilt,
        baseline_revision="c" * 40,
        source_export_fingerprint="d" * 64,
    )
    assert second_plan["requires_camera_transform_migration"] is False
    assert second_plan["baseline_wrist_rotation_indices"] == []
    assert second_plan["to_append"] == len(newer_incoming_rows)
    rebuilt_again = tmp_path / "second_rebuild"
    second_evidence = rebuild_logical_dataset(
        newer_incoming, rebuilt, second_plan, rebuilt_again, lerobot_python=interpreter
    )
    assert second_evidence["official_reload"] == "PASS"
    assert second_evidence["migrated_baseline_episodes"] == 0

    def rotated(frames):
        return [np.rot90(frame, 2) for frame in frames]

    (
        baseline_head,
        baseline_wrist,
        migrated_head,
        migrated_wrist,
        second_head,
        second_wrist,
    ) = (
        decoded["pixels"]
        for decoded in _decode_anchors(
            interpreter,
            [
                (baseline, 2, "observation.images.head"),
                (baseline, 2, "observation.images.wrist"),
                (rebuilt, 2, "observation.images.head"),
                (rebuilt, 2, "observation.images.wrist"),
                (rebuilt_again, 2, "observation.images.head"),
                (rebuilt_again, 2, "observation.images.wrist"),
            ],
        )
    )
    for old, migrated, second in zip(
        zip(baseline_wrist, rotated(baseline_wrist)),
        migrated_wrist,
        second_wrist,
        strict=True,
    ):
        # Exactly one 180-degree wrist migration, not zero and not two.
        assert _mae(old[1], migrated) <= 30
        assert _mae(old[0], migrated) > 30
        # The second rebuild keeps the migrated orientation untouched.
        assert _mae(migrated, second) <= 30
        assert _mae(old[1], second) <= 30
        assert _mae(old[0], second) > 30
    for old, migrated, second in zip(
        zip(baseline_head, rotated(baseline_head)),
        migrated_head,
        second_head,
        strict=True,
    ):
        # The head camera never rotates through either rebuild.
        assert _mae(old[0], migrated) <= 30
        assert _mae(old[0], second) <= 30
        assert _mae(old[1], second) > 30
