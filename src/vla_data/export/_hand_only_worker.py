"""Standalone pinned LeRobot worker. Only synthetic inspection artifacts."""

import json
import socket
import sys
from pathlib import Path

import numpy as np
from _worker import library, require
from PIL import Image

FLIP = [9, 12, 14]  # index_j1, middle_j1, little_j1 carry gain -1 in SG100HardwareMap


def training_domain(vector, source_domain):
    """Same one-time conversion as the standard exporter: canonical -> SDK-user radians."""
    value = vector.astype(np.float32)
    if source_domain == "canonical_rad":
        value[FLIP] *= -1.0
    return value


def write(request):
    module = library()
    plan, output = request["plan"], Path(request["output"])
    require(
        plan["simulation"] is True and plan["training_ready"] is False, "synthetic-only"
    )
    source = Path(plan["curated_path"])
    with np.load(source / "trajectory.npz", allow_pickle=False) as archive:
        values = dict(archive)
    features = {
        key: {"dtype": "float32", "shape": (17,), "names": [key]}
        for key in ("observation.state", "recorded_action")
    }
    first = (
        source / "media/head/rgb" / f"{int(values['head_rgb_frame_index'][0]):06d}.jpg"
    )
    height, width = np.asarray(Image.open(first)).shape[:2]
    for role in ("head", "right_wrist"):
        features["observation.images." + role] = {
            "dtype": "image",
            "shape": (height, width, 3),
            "names": ["height", "width", "channels"],
        }
    dataset = module.LeRobotDataset.create(
        repo_id="local/g7-hand-only-inspection",
        root=output / "dataset",
        robot_type="rm65_sg100",
        fps=int(plan["fps"]),
        features=features,
        use_videos=False,
        image_writer_threads=1,
        image_writer_processes=0,
    )
    masks, generations, source_rows, episode_indices = [], [], [], []
    for episode in plan["episodes"]:
        for i in range(episode["source_start"], episode["source_end"]):
            frame = {
                "observation.state": training_domain(
                    values["robot_qpos_17d_rad"][i], plan["source_observation_domain"]
                ),
                "recorded_action": training_domain(
                    values["robot_qcmd_17d_rad"][i], plan["source_action_domain"]
                ),
                "task": plan["task"],
            }
            for role, key in (
                ("head", "head_rgb_frame_index"),
                ("right_wrist", "right_wrist_rgb_frame_index"),
            ):
                path = (
                    source / "media" / role / "rgb" / f"{int(values[key][i]):06d}.jpg"
                )
                frame["observation.images." + role] = np.asarray(
                    Image.open(path).convert("RGB")
                )
            dataset.add_frame(frame)
            masks.append(values["expert_action_mask"][i])
            generations.append(values["hand_mode_generation"][i])
            source_rows.append(i)
            episode_indices.append(episode["lerobot_episode_index"])
        dataset.save_episode()
    dataset.stop_image_writer()
    provenance = []
    for episode in plan["episodes"]:
        provenance.append(
            dict(
                episode,
                episode_source=plan["episode_source"],
                input_source=plan["input_source"],
                episode_tags=plan["episode_tags"],
                label_contract=plan["label_contract"],
                observation_domain=plan["observation_domain"],
                action_domain=plan["action_domain"],
                expert_labels="../../expert_labels.npz",
                training_ready=False,
                publication_allowed=False,
            )
        )
    (output / "dataset/meta/source_provenance.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in provenance)
    )
    np.savez(
        output / "expert_labels.npz",
        expert_action_mask=np.asarray(masks, dtype=bool),
        hand_mode_generation=np.asarray(generations, dtype=np.int64),
        source_curated_index=np.asarray(source_rows, dtype=np.int64),
        lerobot_episode_index=np.asarray(episode_indices, dtype=np.int64),
    )
    return {"written": len(masks)}


def read(request):
    module = library()
    plan, output = request["plan"], Path(request["output"])
    dataset = module.LeRobotDataset(
        "local/g7-hand-only-inspection", root=output / "dataset"
    )
    require(
        "action" not in dataset.features, "unmasked legacy action feature prohibited"
    )
    require("recorded_action" in dataset.features, "recorded action missing")
    with np.load(output / "expert_labels.npz", allow_pickle=False) as archive:
        labels = dict(archive)
    with np.load(
        Path(plan["curated_path"]) / "trajectory.npz", allow_pickle=False
    ) as archive:
        source = dict(archive)
    count = len(dataset)
    require(
        set(labels)
        == {
            "expert_action_mask",
            "hand_mode_generation",
            "source_curated_index",
            "lerobot_episode_index",
        },
        "unexpected label sidecar fields",
    )
    for key in (
        "hand_mode_generation",
        "source_curated_index",
        "lerobot_episode_index",
    ):
        require(
            labels[key].shape == (count,) and labels[key].dtype == np.dtype(np.int64),
            "typed per-step indices required",
        )
    require(
        labels["expert_action_mask"].shape == (count, 17), "mask/frame count mismatch"
    )
    require(
        labels["expert_action_mask"].dtype == np.dtype(bool), "boolean masks required"
    )
    require(
        not labels["expert_action_mask"][:, :6].any(), "policy arm labels prohibited"
    )
    require(
        labels["expert_action_mask"][:, 6:].any(axis=1).all(),
        "non-expert row prohibited",
    )
    provenance = [
        json.loads(line)
        for line in (output / "dataset/meta/source_provenance.jsonl")
        .read_text()
        .splitlines()
    ]
    require(
        len(provenance) == len(plan["episodes"]), "provenance episode count mismatch"
    )
    for stored, episode in zip(provenance, plan["episodes"]):
        for key, value in episode.items():
            require(stored.get(key) == value, "provenance episode index mismatch")
        for key in ("episode_source", "input_source", "episode_tags", "label_contract"):
            require(stored.get(key) == plan[key], "provenance source mismatch")
        for key in ("observation_domain", "action_domain"):
            require(stored.get(key) == plan[key], "provenance hand domain mismatch")
        require(
            stored.get("training_ready") is False
            and stored.get("publication_allowed") is False,
            "offline eligibility changed",
        )
    expected = [
        (episode["lerobot_episode_index"], i)
        for episode in plan["episodes"]
        for i in range(episode["source_start"], episode["source_end"])
    ]
    require(len(expected) == count, "episode length mismatch")
    for index, (episode, i) in enumerate(expected):
        row = dataset[index]
        require(
            int(row["episode_index"])
            == episode
            == int(labels["lerobot_episode_index"][index]),
            "final episode index mismatch",
        )
        require(
            int(labels["source_curated_index"][index]) == i, "source index mismatch"
        )
        require(
            np.array_equal(
                np.asarray(row["recorded_action"]),
                training_domain(
                    source["robot_qcmd_17d_rad"][i], plan["source_action_domain"]
                ),
            ),
            "recorded action changed",
        )
        require(
            np.array_equal(
                np.asarray(row["observation.state"]),
                training_domain(
                    source["robot_qpos_17d_rad"][i], plan["source_observation_domain"]
                ),
            ),
            "observation changed",
        )
        require(
            np.array_equal(
                labels["expert_action_mask"][index], source["expert_action_mask"][i]
            ),
            "mask changed",
        )
        require(
            labels["hand_mode_generation"][index] == source["hand_mode_generation"][i],
            "generation changed",
        )
    horizon = request["horizon"]
    windows = []
    for start in range(count - horizon + 1):
        end = start + horizon
        if (
            len(set(labels["lerobot_episode_index"][start:end])) == 1
            and len(set(labels["hand_mode_generation"][start:end])) == 1
        ):
            windows.append([start, end])
    # Equivalent old-loader action lookup must fail. No training task is run.
    legacy_refused = False
    try:
        dataset[0]["action"]
    except KeyError:
        legacy_refused = True
    require(legacy_refused, "legacy unmasked label access must fail")
    first = dataset[0]
    return {
        "status": "PASS",
        "frames": count,
        "episodes": len(plan["episodes"]),
        "windows": windows,
        "episode_tags": plan["episode_tags"],
        "episode_source": plan["episode_source"],
        "input_source": plan["input_source"],
        "observation_domain": plan["observation_domain"],
        "source_observation_domain": plan["source_observation_domain"],
        "action_domain": plan["action_domain"],
        "source_action_domain": plan["source_action_domain"],
        # Stored first-frame hand slices beside their curated sources, as read-domain evidence.
        "domain_sample": {
            "curated_state_hand": source["robot_qpos_17d_rad"][0, 6:].astype(np.float32).tolist(),
            "state_hand": np.asarray(first["observation.state"])[6:].tolist(),
            "curated_action_hand": source["robot_qcmd_17d_rad"][0, 6:].astype(np.float32).tolist(),
            "action_hand": np.asarray(first["recorded_action"])[6:].tolist(),
        },
        "legacy_action_access": "REFUSED",
        "simulation": True,
        "training_ready": False,
        "publication_allowed": False,
    }


def main():
    def no_network(*args, **kwargs):
        raise RuntimeError("network prohibited in offline inspection")

    socket.socket.connect = no_network
    mode, req, res = sys.argv[1:]
    result = {"write": write, "read": read}[mode](json.loads(Path(req).read_text()))
    Path(res).write_text(json.dumps(result))


if __name__ == "__main__":
    main()
