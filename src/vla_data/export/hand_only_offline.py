"""Explicit local-only LeRobot inspection artifacts for synthetic hand corrections.

Standard exporter and row features remain unchanged. These artifacts deliberately
have recorded_action, never the action feature expected by unmasked trainers.
State and recorded_action hands are stored in SG100 SDK-user radians, the domain
of the checkpoint hand backend and of the policy's hand state proxy, converted
once here with the standard exporter's rule.
"""

import argparse
import hashlib
import itertools
import json
import os
import subprocess
import tempfile
from pathlib import Path
from types import MappingProxyType

import numpy as np

from vla_data.io.curated_episode import CuratedEpisode
from vla_data.validation.curated_v1 import validate_curated_episode

TRAINING_DOMAIN = "sdk_user_rad"
HAND_DOMAINS = ("canonical_rad", "sdk_user_rad")
# Only the mask-preserving AVP curator writes hand_only_v1, and its hand state is canonical.
CURATED_STATE_DOMAIN = "canonical_rad"


def _hand_domain(value, name):
    if value not in HAND_DOMAINS:
        raise ValueError(f"unknown {name}: {value!r}")
    return value


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_source(curated, capture_manifest=None):
    episode = CuratedEpisode.load(curated)
    metadata = dict(episode.metadata)
    captured = None
    if capture_manifest is not None:
        captured = json.loads(Path(capture_manifest).read_text())
        if (
            captured.get("episode_source") != "online_takeover"
            or captured.get("input_source") != "g7"
            or captured.get("simulation") is not True
            or captured.get("training_ready") is not False
        ):
            raise ValueError("explicit synthetic G7 capture provenance required")
        # Normalize the known G7 input identifier to the approved HF provenance.
        # No readiness flag or numerical action is rewritten.
        if metadata.get("episode_source") != "online_takeover":
            raise ValueError("capture/source provenance disagreement")
        if "input_source" in metadata and metadata["input_source"] != "glove":
            raise ValueError("capture/source provenance disagreement")
        metadata["input_source"] = "glove"
        if "episode_tags" not in metadata:
            metadata["episode_tags"] = ["dagger"]
        if (
            not isinstance(metadata["episode_tags"], list)
            or "dagger" not in metadata["episode_tags"]
        ):
            raise ValueError("capture/source provenance disagreement")
        # The curator's hand state is canonical; a capture that claims another domain disagrees.
        if _hand_domain(captured.get("state_hand_domain", CURATED_STATE_DOMAIN), "state_hand_domain") != CURATED_STATE_DOMAIN:
            raise ValueError("capture/source provenance disagreement")
        captured = {
            key: captured[key]
            for key in (
                "episode_source",
                "input_source",
                "simulation",
                "training_ready",
            )
        }
    if (
        metadata.get("simulation") is not True
        or metadata.get("training_ready") is not False
        or metadata.get("hardware_execution") is not False
        or metadata.get("label_contract") != "hand_only_v1"
    ):
        raise ValueError(
            "only explicit non-training, non-hardware synthetic hand-only episodes accepted"
        )
    normalized = CuratedEpisode(
        episode.episode_dir, MappingProxyType(metadata), episode.trajectory
    )
    report = validate_curated_episode(normalized)
    if not report.passed:
        raise ValueError("; ".join(report.errors))
    for key in ("robot_qpos_17d_rad", "robot_qcmd_17d_rad"):
        with np.errstate(over="ignore", invalid="ignore"):
            stored = normalized.trajectory[key].astype(np.float32)
        if not np.isfinite(stored).all():
            raise ValueError("finite float32 storage required")
    return normalized, captured


def make_plan(curated, capture_manifest=None):
    episode, captured = load_source(curated, capture_manifest)
    trajectory = episode.trajectory
    rows = []
    offsets = episode.segment_offsets
    for number, (start, end) in enumerate(itertools.pairwise(offsets)):
        rows.append(
            {
                "lerobot_episode_index": number,
                "source_start": start,
                "source_end": end,
                "mode_generation": int(trajectory["hand_mode_generation"][start]),
            }
        )
    metadata = episode.metadata
    action_source = _hand_domain(
        metadata.get("action_hand_domain", "canonical_rad"), "action_hand_domain"
    )
    return {
        "schema": "hand_only_offline_v2",
        "simulation": True,
        "training_ready": False,
        "publication_allowed": False,
        "action_feature": "recorded_action",
        "episode_source": metadata["episode_source"],
        "input_source": metadata["input_source"],
        "episode_tags": metadata["episode_tags"],
        "label_contract": "hand_only_v1",
        "curated_path": str(episode.episode_dir),
        "source_sha256": digest(episode.episode_dir / "trajectory.npz"),
        "metadata_sha256": digest(episode.episode_dir / "metadata.json"),
        "capture_manifest": str(Path(capture_manifest).resolve())
        if capture_manifest
        else None,
        "capture_sha256": digest(capture_manifest) if capture_manifest else None,
        "captured_provenance": captured,
        "fps": metadata["dataset_hz"],
        "task": metadata["language_instruction"],
        "observation_domain": TRAINING_DOMAIN,
        "source_observation_domain": CURATED_STATE_DOMAIN,
        "action_domain": TRAINING_DOMAIN,
        "source_action_domain": action_source,
        "episodes": rows,
    }


def call_worker(mode, request, python):
    with tempfile.TemporaryDirectory(prefix="g7-lerobot-worker-") as temporary:
        root = Path(temporary)
        req, res = root / "request.json", root / "response.json"
        req.write_text(json.dumps(request))
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
            JAX_PLATFORMS="cpu",
            PYTHONDONTWRITEBYTECODE="1",
            HF_HOME=str(root / "hf"),
            HF_LEROBOT_HOME=str(root / "lerobot"),
            OMP_NUM_THREADS="2",
        )
        result = subprocess.run(
            [
                str(python),
                "-B",
                str(Path(__file__).with_name("_hand_only_worker.py")),
                mode,
                str(req),
                str(res),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode:
            raise ValueError(result.stderr[-5000:])
        return json.loads(res.read_text())


def export_offline(curated, output, *, lerobot_python, capture_manifest=None):
    plan = make_plan(curated, capture_manifest)
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise ValueError("output must be a new separate directory")
    if Path(plan["curated_path"]) in output.resolve().parents:
        raise ValueError("output must be separate from source")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".hand-only-", dir=output.parent
    ) as temporary:
        stage = Path(temporary) / "artifact"
        stage.mkdir()
        call_worker("write", {"plan": plan, "output": str(stage)}, lerobot_python)
        (stage / "offline_manifest.json").write_text(json.dumps(plan, indent=2))
        evidence = read_offline(stage, lerobot_python=lerobot_python)
        (stage / "readback.json").write_text(json.dumps(evidence, indent=2))
        stage.rename(output)
    return evidence


def read_offline(output, *, lerobot_python, horizon=1):
    output = Path(output)
    plan = json.loads((output / "offline_manifest.json").read_text())
    if (
        plan.get("schema") != "hand_only_offline_v2"
        or plan.get("training_ready") is not False
        or plan.get("publication_allowed") is not False
        or plan.get("simulation") is not True
    ):
        raise ValueError("invalid offline artifact contract")
    current = make_plan(plan["curated_path"], plan["capture_manifest"])
    if plan != current:
        raise ValueError("source or provenance changed")
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError("positive horizon required")
    return call_worker(
        "read",
        {"plan": plan, "output": str(output), "horizon": horizon},
        lerobot_python,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curated", type=Path, required=True)
    parser.add_argument("--capture-manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lerobot-python", type=Path, required=True)
    args = parser.parse_args()
    result = export_offline(
        args.curated,
        args.output,
        lerobot_python=args.lerobot_python,
        capture_manifest=args.capture_manifest,
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
