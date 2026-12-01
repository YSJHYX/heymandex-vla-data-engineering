"""Publication-only punctuation must not change immutable source identities."""

from __future__ import annotations

import json

import pytest

from tests.publish.test_merge import _dataset, _plan
from vla_data.publish.merge import UnverifiableProvenanceError, _source_key
from vla_data.publish.task_normalization import (
    ORIGINAL,
    PUBLISHED,
    RULE,
    published_provenance,
    published_task,
    task_hash,
)


def _read(root):
    return [
        json.loads(line)
        for line in (root / "meta/source_provenance.jsonl").read_text().splitlines()
    ]


def _correct_baseline(root):
    """Reproduce the already-corrected HF metadata, without a new audit record."""
    rows = _read(root)
    for row in rows:
        key, raw_hash, kind, original_hash = _source_key(row)
        row.update(
            source_run_key=key,
            source_raw_sha256=raw_hash,
            source_raw_kind=kind,
            source_original_task_sha256=original_hash,
            task_instruction=PUBLISHED,
            task_instruction_sha256=task_hash(PUBLISHED),
        )
    (root / "meta/source_provenance.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    for name in ["tasks.jsonl", "episodes.jsonl"]:
        p = root / "meta" / name
        p.write_text(p.read_text().replace(ORIGINAL + '"', PUBLISHED + '"'))
    return rows


def test_corrected_hf_baseline_deduplicates_original_local_batch(tmp_path):
    spec = ("same RAW", "episode_000001", ORIGINAL, 5)
    baseline = _dataset(tmp_path / "baseline", [spec])
    baseline_rows = _correct_baseline(baseline)
    incoming = _dataset(
        tmp_path / "incoming", [spec, ("new RAW", "episode_000002", ORIGINAL, 7)]
    )
    original_files = {
        p: p.read_bytes()
        for root in [baseline, incoming]
        for p in root.rglob("*")
        if p.is_file()
    }
    plan = _plan(incoming, baseline)
    assert plan["duplicate_indices"] == [0]
    assert plan["append_indices"] == [1]
    assert plan["provenance"][0]["source_run_key"] == baseline_rows[0]["source_run_key"]
    assert [r["task_instruction"] for r in plan["provenance"]] == [PUBLISHED, PUBLISHED]
    for row in plan["provenance"]:
        assert row["source_original_task_sha256"] == task_hash(ORIGINAL)
        assert row["task_instruction_sha256"] == task_hash(PUBLISHED)
        assert row["task_normalization"]["rule"] == RULE
        assert _source_key(row)[0] == row["source_run_key"]
    assert all(p.read_bytes() == contents for p, contents in original_files.items())


def test_original_and_normalized_provenance_have_same_key(tmp_path):
    root = _dataset(tmp_path / "incoming", [("raw", "episode_000001", ORIGINAL, 3)])
    original = _read(root)[0]
    key, raw_hash, kind, original_hash = _source_key(original)
    published = published_provenance(original, original_hash)
    published.update(
        source_original_task_sha256=original_hash,
        source_run_key=key,
        source_raw_sha256=raw_hash,
        source_raw_kind=kind,
    )
    assert _source_key(published)[0] == key
    assert published_provenance(published, original_hash) == published
    assert original["task_instruction"] == ORIGINAL


@pytest.mark.parametrize(
    "text",
    ["grab the ball", ORIGINAL + "!", " " + ORIGINAL, ORIGINAL + " ", ORIGINAL.lower()],
)
def test_only_exact_motor_instruction_is_normalized(text):
    assert published_task(text) == text


@pytest.mark.parametrize(
    "field",
    [
        "rule",
        "original_instruction",
        "original_sha256",
        "published_instruction",
        "published_sha256",
    ],
)
def test_tampered_normalization_record_is_rejected(field):
    row = {"task_instruction": ORIGINAL, "task_instruction_sha256": task_hash(ORIGINAL)}
    published = published_provenance(row, task_hash(ORIGINAL))
    published["task_normalization"][field] = "tampered"
    with pytest.raises(ValueError, match="normalization record"):
        published_provenance(published, task_hash(ORIGINAL))


def test_unregistered_rewording_is_still_rejected():
    row = {
        "task_instruction": "Put the motor into the fixture.",
        "task_instruction_sha256": task_hash("Put the motor into the fixture."),
    }
    with pytest.raises(ValueError, match="differs from original"):
        published_provenance(row, task_hash(ORIGINAL))


def test_changing_original_identity_is_not_a_valid_repair(tmp_path):
    root = _dataset(tmp_path / "baseline", [("raw", "episode_000001", ORIGINAL, 3)])
    row = _correct_baseline(root)[0]
    row["source_original_task_sha256"] = task_hash(PUBLISHED)
    with pytest.raises(UnverifiableProvenanceError, match="stored source run key"):
        _source_key(row)


def test_punctuated_raw_keeps_its_own_original_identity(tmp_path):
    root = _dataset(tmp_path / "incoming", [("raw", "episode_000001", PUBLISHED, 3)])
    row = _read(root)[0]
    normalized = published_provenance(row, task_hash(PUBLISHED))
    assert normalized == row
    assert "task_normalization" not in normalized


def test_duplicate_incoming_runs_are_still_rejected(tmp_path):
    spec = ("same raw", "episode_000001", ORIGINAL, 3)
    root = _dataset(tmp_path / "incoming", [spec, spec])
    with pytest.raises(UnverifiableProvenanceError, match="incoming batch repeats"):
        _plan(root)
