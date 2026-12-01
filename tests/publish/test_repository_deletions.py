"""HF membership changes must not resurrect deleted immutable source runs."""

import json
import sys
from types import SimpleNamespace

import pytest

from tests.publish.test_merge import _dataset
from vla_data.publish import _hf_worker
from vla_data.publish.local import InvalidDatasetRootError
from vla_data.publish.merge import _source_key, plan_logical_merge


def _keys(root):
    return [
        _source_key(json.loads(line))[0]
        for line in (root / "meta/source_provenance.jsonl").read_text().splitlines()
    ]


def _plan(incoming, baseline, **kwargs):
    return plan_logical_merge(
        incoming,
        baseline,
        baseline_revision="a" * 40,
        source_export_fingerprint="b" * 64,
        **kwargs,
    )


def test_deleted_source_is_skipped_while_live_duplicates_and_new_data_continue(
    tmp_path,
):
    kept = ("kept", "episode_000001", "grab", 5)
    removed = ("removed", "episode_000002", "grab", 3)
    new = ("new", "episode_000003", "grab", 7)
    original = _dataset(tmp_path / "original", [kept, removed])
    baseline = _dataset(tmp_path / "baseline", [kept])
    incoming = _dataset(tmp_path / "incoming", [removed, kept, new])
    p = baseline / "meta/info.json"
    info = json.loads(p.read_text())
    info["published_source_run_keys"] = _keys(original)
    p.write_text(json.dumps(info))
    originals = {
        p: p.read_bytes()
        for root in [baseline, incoming]
        for p in root.rglob("*")
        if p.is_file()
    }
    plan = _plan(incoming, baseline)
    assert plan["excluded_indices"] == [0]
    assert plan["excluded_count"] == 1
    assert plan["duplicate_indices"] == [1]
    assert plan["append_indices"] == [2]
    assert plan["merged_episodes"] == 2 and plan["merged_frames"] == 12
    assert len(plan["published_source_run_keys"]) == 3
    assert plan["excluded_source_runs"][0]["source_run_key"] == _keys(original)[1]
    assert all(p.read_bytes() == raw for p, raw in originals.items())


def test_fresh_computer_recovers_deletion_from_hf_history_without_local_cache(tmp_path):
    kept = ("kept", "episode_000001", "grab", 5)
    removed = ("removed", "episode_000002", "grab", 3)
    original = _dataset(tmp_path / "original", [kept, removed])
    baseline = _dataset(tmp_path / "baseline", [kept])
    incoming = _dataset(tmp_path / "incoming", [removed])
    plan = _plan(incoming, baseline, historical_source_run_keys=_keys(original))
    assert plan["excluded_count"] == 1 and plan["to_append"] == 0
    assert plan["merged_episodes"] == 1 and plan["merged_frames"] == 5


def test_same_raw_file_other_clean_run_is_not_excluded(tmp_path):
    baseline = _dataset(tmp_path / "baseline", [("other", "episode_000000", "grab", 2)])
    removed = _dataset(
        tmp_path / "removed", [("shared raw", "episode_000001", "grab", 3)]
    )
    incoming = _dataset(
        tmp_path / "incoming", [("shared raw", "episode_000001", "grab", 4)]
    )
    plan = _plan(incoming, baseline, historical_source_run_keys=_keys(removed))
    assert plan["excluded_count"] == 0 and plan["to_append"] == 1


@pytest.mark.parametrize("registry", ["not-a-list", ["bad"], ["a" * 64, "a" * 64]])
def test_malformed_membership_registry_fails_closed(tmp_path, registry):
    root = _dataset(tmp_path / "baseline", [("raw", "episode_000001", "grab", 3)])
    p = root / "meta/info.json"
    info = json.loads(p.read_text())
    info["published_source_run_keys"] = registry
    p.write_text(json.dumps(info))
    with pytest.raises(InvalidDatasetRootError, match="registry"):
        _plan(root, root)


def test_history_only_fetches_metadata_and_stops_at_registry_checkpoint(
    tmp_path, monkeypatch
):
    keys = ["a" * 64, "b" * 64, "c" * 64]
    calls = []
    payload = {
        ("head", "meta/info.json"): {},
        ("head", "meta/source_provenance.jsonl"): {"source_run_key": keys[0]},
        ("prior", "meta/info.json"): {"published_source_run_keys": keys[:2]},
    }

    class Api:
        def list_repo_commits(self, repo_id, **kwargs):
            assert kwargs["revision"] == "head"
            return [SimpleNamespace(commit_id=x) for x in ["head", "prior", "older"]]

    class Missing(Exception):
        pass

    def download(repo, filename, **kwargs):
        pair = (kwargs["revision"], filename)
        calls.append(pair)
        if pair not in payload:
            raise Missing()
        p = tmp_path / (pair[0] + filename.replace("/", "_"))
        p.write_text(json.dumps(payload[pair]))
        return str(p)

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(HfApi=Api, hf_hub_download=download),
    )
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub.errors",
        SimpleNamespace(EntryNotFoundError=Missing),
    )
    result = _hf_worker.source_history("owner/repo", "head", str(tmp_path))
    assert result["source_run_keys"] == keys[:2]
    assert result["commits_examined"] == 2
    assert calls == [
        ("head", "meta/info.json"),
        ("head", "meta/source_provenance.jsonl"),
        ("prior", "meta/info.json"),
    ]


def test_legacy_test_artifacts_without_identity_do_not_break_current_dataset(
    tmp_path, monkeypatch
):
    class Api:
        def list_repo_commits(self, *args, **kwargs):
            return [SimpleNamespace(commit_id="legacy")]

    class Missing(Exception):
        pass

    def download(repo, filename, **kwargs):
        if filename == "meta/info.json":
            raise Missing()
        p = tmp_path / "legacy.jsonl"
        p.write_text(json.dumps({"task_instruction": "old test"}) + "\n")
        return str(p)

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(HfApi=Api, hf_hub_download=download),
    )
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub.errors",
        SimpleNamespace(EntryNotFoundError=Missing),
    )
    result = _hf_worker.source_history("owner/repo", "legacy", str(tmp_path))
    assert result["source_run_keys"] == []
    assert result["unidentified_legacy_rows"] == 1
