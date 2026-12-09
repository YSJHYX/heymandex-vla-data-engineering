"""Production D3 length gate, report output, and batch resume behavior."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from vla_data.batch.runner import quality_dataset
from vla_data.cleaning.build_curated_v1 import build_curated_v1
from vla_data.quality.evaluator import evaluate_episode, main
from vla_data.quality.report import aggregate_quality_reports
from vla_data.ui.reasons import translate_reason


@pytest.fixture
def episode_factory(synthetic_raw_episode, tmp_path):
    """Extend the tiny physical fixture while preserving timing and RGB refs."""

    def build(frame_count, episode_id="episode_000007"):
        built = build_curated_v1(synthetic_raw_episode, tmp_path / "build" / episode_id)
        destination = tmp_path / "curated" / episode_id
        destination.parent.mkdir(exist_ok=True)
        episode = built.rename(destination)
        trajectory_path = episode / "trajectory.npz"
        with np.load(trajectory_path, allow_pickle=False) as archive:
            original = {key: archive[key] for key in archive.files}
        indices = np.arange(frame_count) % 2
        blocks = np.arange(frame_count) // 2
        trajectory = {key: value[indices].copy() for key, value in original.items()}
        for key, value in trajectory.items():
            if key.endswith("timestamp_ns"):
                value += blocks * 100
        trajectory["source_tick_index"] = np.arange(frame_count, dtype=np.int64) + 3
        trajectory["next_state_tick_index"] = trajectory["source_tick_index"] + 1
        np.savez(trajectory_path, **trajectory)

        metadata_path = episode / "metadata.json"
        metadata = json.loads(metadata_path.read_text())
        metadata["episode_id"] = episode_id
        metadata["segment_offsets"] = [0, frame_count] if frame_count else []
        metadata_path.write_text(json.dumps(metadata))

        cleaning_path = episode / "cleaning_report.json"
        cleaning = json.loads(cleaning_path.read_text())
        cleaning["accepted_count"] = frame_count
        cleaning["transition_temporal_metrics"] = {
            key: np.resize(values, frame_count).tolist()
            for key, values in cleaning["transition_temporal_metrics"].items()
        }
        cleaning_path.write_text(json.dumps(cleaning))
        return episode

    return build


@pytest.mark.parametrize("frame_count", [0, 1, 299, 300, 301])
def test_episode_length_boundary(episode_factory, tmp_path, frame_count):
    episode = episode_factory(frame_count)
    trajectory_path = episode / "trajectory.npz"
    before = hashlib.sha256(trajectory_path.read_bytes()).hexdigest()

    result = evaluate_episode(episode, tmp_path / "quality")

    report = json.loads(result.report_path.read_text())
    mask = np.load(result.mask_path, allow_pickle=False)
    assert report["transition_count"] == result.transition_count == frame_count
    assert report["config"]["min_episode_frames"] == 300
    assert mask.dtype == np.dtype(bool)
    assert mask.shape == (frame_count,)
    assert hashlib.sha256(trajectory_path.read_bytes()).hexdigest() == before
    if frame_count < 300:
        assert result.status == report["status"] == "REJECT"
        assert result.clean_transition_count == report["clean_transition_count"] == 0
        assert not mask.any()
        reason = (
            f"EPISODE_TOO_SHORT: {frame_count} frames; "
            "minimum required is 300 frames (10 seconds at 30 FPS)"
        )
        assert result.exclusion_reasons == (reason,)
        assert report["exclusion_reasons"] == [reason]
        assert translate_reason(reason)["technical_code"] == "EPISODE_TOO_SHORT"
    else:
        assert result.status == report["status"] == "ACCEPT"
        assert result.clean_transition_count == frame_count
        assert mask.all()
        assert report["d2_validation"]["errors"] == []
        assert result.exclusion_reasons == ()


def test_short_episode_rejects_before_quality_checks(
    episode_factory, tmp_path, monkeypatch
):
    episode = episode_factory(299)
    (episode / "cleaning_report.json").unlink()

    def unexpected(*args, **kwargs):
        pytest.fail("short episodes must reject before other quality checks")

    for name in (
        "validate_curated_episode",
        "evaluate_temporal",
        "evaluate_trajectory",
        "evaluate_visual",
    ):
        monkeypatch.setattr(f"vla_data.quality.evaluator.{name}", unexpected)

    result = evaluate_episode(episode, tmp_path / "quality")

    assert result.status == "REJECT"
    report = json.loads(result.report_path.read_text())
    assert report["d2_validation"]["quality"] == "NOT_RUN"
    assert all(
        report[key] == {} for key in ("temporal", "trajectory", "visual", "activity")
    )
    summary_path = aggregate_quality_reports(
        [result.report_path], tmp_path / "dataset_quality_summary.json"
    )
    summary = json.loads(summary_path.read_text())
    assert summary["status_counts"] == {"REJECT": 1}
    assert summary["clean_transition_count"] == 0
    assert summary["active_joint_distributions"]["active_joint_count"]["count"] == 0


def test_batch_rejection_is_isolated_and_resumes_with_zero_clean_frames(
    episode_factory, tmp_path
):
    short = episode_factory(299)
    episode_factory(300, "episode_000008")
    output = tmp_path / "quality"

    first = quality_dataset(short.parent, output, workers=2)
    resumed = quality_dataset(short.parent, output, workers=2)

    assert [item.status for item in first.results] == ["REJECT", "ACCEPT"]
    assert [item.transitions_valid for item in first.results] == [0, 300]
    assert first.failed_count == 0
    assert first.summary["eligibility_counts"]["REJECT"] == 1
    assert [item.status for item in resumed.results] == ["SKIPPED", "SKIPPED"]
    assert [item.outcome for item in resumed.results] == ["REJECT", "ACCEPT"]
    assert [item.transitions_valid for item in resumed.results] == [0, 300]
    assert first.results[0].message == resumed.results[0].message
    assert "EPISODE_TOO_SHORT: 299 frames" in resumed.results[0].message


@pytest.mark.parametrize("old_status", ["ACCEPT", "REJECT"])
def test_historical_short_report_is_rechecked(episode_factory, tmp_path, old_status):
    episode = episode_factory(299)
    output = tmp_path / "quality"
    result = evaluate_episode(episode, output / episode.name)
    report = json.loads(result.report_path.read_text())
    report["config"].pop("min_episode_frames")
    report["status"] = old_status
    report["exclusion_reasons"] = []
    report["clean_transition_count"] = 299 if old_status == "ACCEPT" else 0
    result.report_path.write_text(json.dumps(report))
    np.save(result.mask_path, np.full(299, old_status == "ACCEPT", dtype=bool))

    rerun = quality_dataset(episode.parent, output)

    assert rerun.results[0].status == "REJECT"
    assert rerun.results[0].transitions_valid == 0
    assert "EPISODE_TOO_SHORT" in rerun.results[0].message
    updated = json.loads(result.report_path.read_text())
    assert updated["config"]["min_episode_frames"] == 300
    assert not np.load(result.mask_path, allow_pickle=False).any()


def test_episode_cli_prints_rejection_reason(episode_factory, tmp_path, capsys):
    episode = episode_factory(299)

    assert main(["episode", str(episode), str(tmp_path / "quality")]) == 0

    assert "EPISODE_TOO_SHORT: 299 frames" in capsys.readouterr().out
