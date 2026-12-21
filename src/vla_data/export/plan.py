"""Contiguous-run planning for direct D2+D3 and optional semantic exports."""

import hashlib
import json
import math
from collections.abc import Collection
from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image

from vla_data.annotation.eligibility import EligibilityError, evaluate_eligibility
from vla_data.contracts import raw_identity, source_contract as contract
from vla_data.batch.discovery import discover_curated_episodes
from vla_data.episode_tags import episode_tags
from vla_data.export.camera_transform import camera_export_transform_contract
from vla_data.io.curated_episode import CuratedEpisode
from vla_data.manifest import SplitConfig
from vla_data.manifest.schema import OUTPUT_FILES
from vla_data.manifest.split import assign_splits
from vla_data.manifest.validator import validate_training_manifest
from vla_data.validation.curated_v1 import validate_curated_episode

CODEBASE_VERSION = "v2.1"
CAMERAS = {"observation.images.head": "head", "observation.images.wrist": "right_wrist"}
HAND_ONLY_CONTRACT = "hand_only_v1"
# A real-robot DAgger export stores, per frame, which joints the human drove. The arm never is.
MASK_FEATURE = "expert_action_mask"


def _validate_dataset_name(dataset_name: str) -> None:
    if not dataset_name or any(
        c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
        for c in dataset_name
    ):
        raise ValueError(
            "dataset-name must contain only letters, digits, hyphen or underscore"
        )


def _task_instruction(episode: CuratedEpisode) -> str:
    """Map the frozen D2 field to the model-facing name without rewriting it."""

    value = episode.metadata.get("language_instruction")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("collection-time task instruction is missing or empty")
    return value


def _action_hand_domain(episode: CuratedEpisode) -> str:
    domain = episode.metadata.get("action_hand_domain", "canonical_rad")
    if domain not in ("canonical_rad", "sdk_user_rad"):
        raise ValueError(f"unknown action_hand_domain: {domain!r}")
    return domain


def _state_hand_domain(episode: CuratedEpisode) -> str:
    """Where the stored hand state lives. D2 keeps SDK-user feedback; the AVP curator, the only
    source of hand-only episodes, keeps canonical angles. Both are published as SDK-user."""

    domain = episode.metadata.get(
        "state_hand_domain",
        "canonical_rad"
        if episode.metadata.get("label_contract") == HAND_ONLY_CONTRACT
        else "sdk_user_rad",
    )
    if domain not in ("canonical_rad", "sdk_user_rad"):
        raise ValueError(f"unknown state_hand_domain: {domain!r}")
    return domain


def _cleaning_report(loaded: CuratedEpisode) -> dict:
    report_path = loaded.episode_dir / "cleaning_report.json"
    if not report_path.is_file():
        return {}
    report = json.loads(report_path.read_text())
    if not isinstance(report, dict):
        raise TypeError("the cleaning report is not an object")
    return report


def _raw_kind(loaded: CuratedEpisode, report: dict) -> str | None:
    """The kind of the RAW episode a curated episode was cleaned from, as its cleaning recorded it (the
    Curated status as a fallback). None when nothing says."""

    kind = (report.get("source_provenance") or {}).get("dataset_status")
    kind = kind if isinstance(kind, str) and kind else loaded.metadata.get("source_dataset_status")
    return kind if isinstance(kind, str) and kind else None


FINISH_NOT_MEASURED = "FINISH_NOT_CONFIRMED_BY_MEASUREMENT"


def _takeover_finish(loaded: CuratedEpisode) -> dict:
    """How a hand takeover ended, as its curated episode carries it from the RAW episode."""
    finish = loaded.metadata.get("takeover_finish")
    return finish if isinstance(finish, dict) else {}


def finish_confirmed_by(finish: dict, confirmed: bool) -> str | None:
    """Who confirmed the end of a takeover, as the curator carried it and as the operator's word allow; None
    when nobody did.

    A measured posture at Mode 2 confirms its own. Where the deployment measured nothing and the takeover
    ended on the session's confirmation and the backend's acknowledgement, only the operator who watched it
    can confirm the end, and only for a takeover named as confirmed (``confirmed_finish``; the user's decision
    of 2026-12-21). A takeover that states no end, or another one, is confirmed by nobody.
    """

    if (
        finish.get("measured") is True
        and finish.get("finish_basis") == contract.FINISH_BASIS_MEASURED
        and finish.get("physical_confirmation") is True
    ):
        return contract.FINISH_CONFIRMED_BY_MEASUREMENT
    if confirmed and finish.get("finish_basis") == contract.FINISH_BASIS_ACKNOWLEDGED:
        return contract.FINISH_CONFIRMED_BY_OPERATOR
    return None


def _source_reasons(loaded: CuratedEpisode, report: dict, takeover: bool = False, confirmed: bool = False) -> list[str]:
    """Why a curated episode is not a training source: its RAW kind is not a captured one, it is a test
    stand-in, or -- for a takeover -- its end was confirmed by nobody.

    An allow list: what is not named as captured is not exported, whatever else it calls itself. The end of
    a takeover is read from what the curator carried from the RAW episode (``takeover_finish``), which
    states a measured posture, or the session's confirmation with an acknowledgement where the deployment
    measured nothing, or nothing at all; it is not read from ``training_ready``, the RAW kind or any
    single flag an operator could set. A measured posture confirms the end. Where nothing was measured, the
    takeover is training data only when the operator who watched it is named as having confirmed its end
    (``confirmed``, the user's decision of 2026-12-21); otherwise it is complete and kept, and not exported.
    """

    kind = _raw_kind(loaded, report)
    reasons = []
    if kind is None or kind not in contract.CAPTURED_RAW_KINDS:
        reasons.append("SYNTHETIC_TEST_ONLY" if kind and "SYNTHETIC" in kind.upper() else "RAW_KIND_NOT_CAPTURED")
    if contract.stand_in(loaded.metadata) or contract.stand_in(report):
        reasons.append("SYNTHETIC_STAND_IN")
    if takeover and finish_confirmed_by(_takeover_finish(loaded), confirmed) is None:
        reasons.append(FINISH_NOT_MEASURED)
    return reasons


# How the RAW episode states a takeover's end and what its grasp mode stood on (dagger_raw.build_arrays).
RAW_FINISH_KEYS = ("takeover_finish_basis", "takeover_physical_confirmation", "takeover_mode_source_trusted")
_NOTHING = {"", "none", "unknown"}


def raw_takeover_facts(raw_path: str | Path) -> dict:
    """What a RAW episode itself states of how its takeover ended and what its grasp mode stood on: the
    three values in its arrays, and beside its media the recorder's own words. None where a RAW episode
    states nothing (one recorded before it did)."""
    raw_path = Path(raw_path)
    facts = {"finish_basis": None, "physical_confirmation_state": None, "mode_source_trusted": None,
             "physical_confirmation": None, "stated": None}
    try:
        with np.load(raw_path, allow_pickle=False) as archive:
            if all(key in archive.files for key in RAW_FINISH_KEYS):
                basis, state = (str(archive[key][()]) for key in RAW_FINISH_KEYS[:2])
                facts.update(
                    finish_basis=None if basis.lower() in _NOTHING else basis,
                    physical_confirmation_state=None if state.lower() in _NOTHING else state,
                    mode_source_trusted=bool(archive[RAW_FINISH_KEYS[2]][()]),
                )
    except (OSError, ValueError, KeyError) as exc:
        raise ValueError(f"RAW_FINISH_UNREADABLE: {raw_path}: {exc}") from exc
    sidecar = raw_identity.raw_media_root(raw_path) / "metadata.json"
    if sidecar.is_file():
        finish = json.loads(sidecar.read_text(encoding="utf-8")).get("finish")
        if isinstance(finish, dict):
            facts["physical_confirmation"] = finish.get("physical_confirmation")
            facts["stated"] = {"finish_basis": finish.get("finish_basis"), "physical_state": finish.get("physical_state")}
    return facts


def finish_problem(loaded: CuratedEpisode, report: dict) -> str | None:
    """Why what the curator carried of a takeover's end is not what was recorded of it, or None.

    The export decides on what the curator carried (``takeover_finish`` in the curated metadata). That is a
    file an operator can edit, so it is not taken on its word: the RAW episode is read again, and what its
    arrays state -- covered by the identity whose record the export has just compared with what is on disk --
    must be what was carried. A curated episode that says "measured" over a RAW episode that does not is
    refused, here, whatever else it says.

    A RAW episode archived elsewhere is not judged, as its identity is not (``raw_identity``): the curator's
    other record of the end, in the cleaning report, is what stands beside the first. The two must say the
    same thing, and a takeover the report names as ending without a measured posture is not measured because
    the metadata alone says so. Records rewritten alike where nothing of the RAW episode is left are not told
    apart here; the identity the row states still leads back to the archived RAW episode.
    """
    carried = _takeover_finish(loaded)
    raw_path = loaded.metadata.get("source_episode_path")
    if not isinstance(raw_path, str) or not raw_path or not Path(raw_path).is_file():
        return finish_problem_without_raw(carried, report)
    facts = raw_takeover_facts(raw_path)

    def carried_or_none(value):
        return None if value in (None, "") else value

    def disagrees(name, carried_value, raw_value):
        return (f"CURATED_FINISH_DISAGREES_WITH_RAW: the cleaning carried {name}={carried_value!r} for this "
                f"takeover; its RAW episode states {raw_value!r}")

    stated = facts["stated"]
    if facts["finish_basis"] is None and facts["physical_confirmation_state"] is None and facts["mode_source_trusted"] is None:
        if stated is None and (carried.get("finish_basis") or carried.get("physical_confirmation_state")):
            # The RAW episode states no end of its takeover; the cleaning carried one anyway.
            return disagrees("finish_basis", carried.get("finish_basis"), None)
        return None
    for name, raw_value in (
        ("finish_basis", facts["finish_basis"]),
        ("physical_confirmation_state", facts["physical_confirmation_state"]),
        ("mode_source_trusted", facts["mode_source_trusted"]),
    ):
        if carried_or_none(carried.get(name)) != raw_value:
            return disagrees(name, carried.get(name), raw_value)
    if stated is not None:
        if (stated.get("finish_basis") or None) != facts["finish_basis"]:
            return (f"RAW_CHANGED_AFTER_RECORDING: the arrays and the metadata of this RAW episode disagree on "
                    f"how the takeover ended ({facts['finish_basis']} against {stated.get('finish_basis')})")
        if carried.get("physical_confirmation") != facts["physical_confirmation"]:
            return disagrees("physical_confirmation", carried.get("physical_confirmation"),
                             facts["physical_confirmation"])
    if carried.get("measured") is True and facts["finish_basis"] != contract.FINISH_BASIS_MEASURED:
        return (f"CURATED_FINISH_DISAGREES_WITH_RAW: the cleaning calls this takeover's end measured; its RAW "
                f"episode states {facts['finish_basis']!r}")
    return None


BLOCKER_FINISH_NOT_MEASURED = "FINISH_NOT_CONFIRMED_BY_MEASUREMENT"  # the AVP curator's name for it


def finish_problem_without_raw(carried: dict, report: dict) -> str | None:
    """``finish_problem`` where the RAW episode is archived elsewhere: the cleaning report, the curator's other
    record, is compared with the curated metadata. An end that is not said to be measured is left to
    ``_source_reasons``; only one said to be measured has to stand on both records."""
    if carried.get("measured") is not True:
        return None
    reported = report.get("takeover_finish")
    if not isinstance(reported, dict) or reported != carried:
        return (f"CURATED_FINISH_DISAGREES_WITH_REPORT: the cleaning carried {carried} of this takeover's end in "
                f"the metadata and {reported} in its report")
    if BLOCKER_FINISH_NOT_MEASURED in (report.get("training_blockers") or []):
        return (f"CURATED_FINISH_DISAGREES_WITH_REPORT: the cleaning names {BLOCKER_FINISH_NOT_MEASURED} as a "
                f"training blocker of this takeover; its metadata says the end was measured")
    return None


def contiguous_runs(
    offsets: tuple[int, ...], mask: np.ndarray
) -> list[tuple[int, int, int, int]]:
    """(segment, local run number, inclusive start, exclusive end)."""
    if mask.dtype != np.dtype(bool) or mask.ndim != 1:
        raise ValueError("quality mask must be 1D bool")
    if (
        not offsets
        or offsets[0] != 0
        or offsets[-1] != len(mask)
        or any(a >= b for a, b in pairwise(offsets))
    ):
        raise ValueError("invalid D2 segment offsets")
    result = []
    for segment, (start, end) in enumerate(pairwise(offsets)):
        number = 0
        index = start
        while index < end:
            if not mask[index]:
                index += 1
                continue
            begin = index
            while index < end and mask[index]:
                index += 1
            result.append((segment, number, begin, index))
            number += 1
    return result


def source_identity(loaded: CuratedEpisode, report: dict, *, takeover: bool) -> dict:
    """Where a curated episode came from: the kind of its RAW episode and that episode's identity.

    The identity is the one the cleaning recorded, taken when the recording completed or when the curator
    first read the RAW; it is never taken here in place of a record. What is still on disk of the RAW is
    compared with it: a RAW episode that changed after it was cleaned is refused (``RAW_CHANGED_AFTER_CLEANING``),
    and a takeover whose cleaning recorded no identity is refused too (``RAW_IDENTITY_MISSING``): it is cleaned
    again by a curator that records one. A demonstration cleaned before any record existed gets its identity
    here, said to be taken at export; one whose RAW is gone and that recorded nothing has none.

    ``media``: a takeover's media is compared again; a demonstration's record is carried as it is.
    """
    kind = _raw_kind(loaded, report)
    recorded = raw_identity.recorded_identity(loaded.episode_dir)
    if recorded is None:
        if takeover:
            raise ValueError("RAW_IDENTITY_MISSING: the cleaning of this episode recorded no RAW identity")
        raw_path = loaded.metadata.get("source_episode_path")
        media_root = raw_identity.raw_media_root(raw_path) if isinstance(raw_path, str) and raw_path else None
        if raw_path is None or not Path(raw_path).is_file():
            return {"kind": kind, "identity": None}
        identity = {
            **contract.raw_identity(raw_path, media_root),
            "stage": "export",
            "established_by": "vla_data.export.plan",
        }
    else:
        problems = raw_identity.identity_problems(loaded.episode_dir, media=takeover)
        if problems:
            raise ValueError("RAW_CHANGED_AFTER_CLEANING: " + "; ".join(problems))
        identity = {**recorded, "stage": recorded.get("stage", "first_read")}
    return {"kind": kind, "identity": identity}


def _row_identity(identity: dict | None) -> dict:
    """The RAW identity as a provenance row keeps it, beside ``source_raw_sha256``, which is its first part."""
    if not identity:
        return {}
    return raw_identity.row_identity(
        identity, stage=identity.get("stage", "first_read"), established_by=identity.get("established_by")
    )


def source_run(source_id: str, start: int, end: int, instruction: str, identity: dict, finish_basis: str | None = None) -> dict:
    """What names a run and ties it to its RAW episode: the digest of the RAW arrays, the source run key
    and the run id made of it. None of it when the source states no RAW identity. A takeover's key also
    names how the takeover ended (``finish_basis``); a demonstration states none and keeps its key."""
    digest = (identity or {}).get(contract.RAW_ARRAYS)
    if not contract.is_sha256(digest):
        return {"source_raw_sha256": None, "source_raw_kind": None, "source_run_key": None, "export_run_id": None}
    key = contract.source_run_key(
        source_raw_sha256=digest,
        source_episode_id=source_id,
        source_start_index=start,
        source_end_index=end,
        task_sha256=contract.task_digest(instruction),
        finish_basis=finish_basis,
    )
    return {"source_raw_sha256": digest, "source_run_key": key, "export_run_id": contract.export_run_id(key)}


def storage_vector(values: np.ndarray) -> tuple[np.ndarray, float]:
    if values.ndim != 2 or values.shape[1] != 17 or not np.all(np.isfinite(values)):
        raise ValueError("source vectors must be finite [N,17]")
    converted = values.astype(np.float32)
    if not np.all(np.isfinite(converted)):
        raise ValueError("float32 cast overflow")
    error = (
        float(np.max(np.abs(converted.astype(np.float64) - values)))
        if values.size
        else 0.0
    )
    return converted, error


def make_mainline_plan(
    curated_root: str | Path,
    quality_root: str | Path,
    dataset_name: str = "vla-local",
    *,
    split_config: SplitConfig | None = None,
    episode: str | None = None,
    dagger: bool = False,
    confirmed_finish: Collection[str] = (),
) -> dict:
    """Plan the production path directly from validated D2 and D3 artifacts.

    One uninterrupted True run inside one D2 physical segment becomes one
    LeRobot episode. D4/D5 files are intentionally neither accepted nor read.

    ``dagger`` plans a real-robot DAgger export: hand-only takeovers only, with their expert
    masks stored per frame. A normal plan refuses those episodes, as it always did.

    ``confirmed_finish`` names, by episode id, the takeovers of a DAgger batch whose end the operator
    who watched them confirmed by hand (the user's decision of 2026-12-21). It lifts one refusal and no
    other: a takeover that ended on the session's confirmation and the backend's acknowledgement, for want
    of a measurement, is exported for such a name, and its rows say who confirmed the end. A name that is
    not in the batch, or one of a takeover that ended another way, stops the plan.
    """

    _validate_dataset_name(dataset_name)
    split_config = split_config or SplitConfig()
    curated = Path(curated_root).resolve()
    quality = Path(quality_root).resolve()
    discovered = discover_curated_episodes(curated, episode=episode)
    if discovered.issues:
        raise ValueError(
            "invalid Curated discovery: "
            + "; ".join(f"{issue.path}: {issue.message}" for issue in discovered.issues)
        )

    features = {
        "observation.state": {"dtype": "float32", "shape": [17], "names": ["state"]},
        "action": {"dtype": "float32", "shape": [17], "names": ["action"]},
    }
    if dagger:
        features[MASK_FEATURE] = {"dtype": "bool", "shape": [17], "names": ["expert"]}
    candidates: list[dict] = []
    sources: list[dict] = []
    identities: list[list[object]] = []
    fps_values: set[int] = set()

    for item in discovered.episodes:
        source = {
            "episode_id": item.episode_id,
            "split": None,
            "eligibility": "EXCLUDED",
            "reasons": [],
            "d2_segments": 0,
            "selected_transitions": 0,
            "export_runs": 0,
            "source_dataset_status": None,
            "origin": None,
            "expert_training_status": None,
            "training_use_status": "NOT_FOR_REAL_MODEL_TRAINING",
            "finish_confirmed_by": None,
        }
        sources.append(source)
        try:
            loaded = CuratedEpisode.load(item.episode_path)
            hand_only = loaded.metadata.get("label_contract") == HAND_ONLY_CONTRACT
            if dagger and not hand_only:
                source["reasons"].append("DAGGER_EXPORT_REQUIRES_HAND_ONLY")
                continue
            if hand_only and not dagger:
                source["reasons"].append("HAND_ONLY_REQUIRES_OFFLINE_MASKED_ARTIFACT")
                continue
            source["source_dataset_status"] = loaded.metadata.get(
                "source_dataset_status"
            )
            source["expert_training_status"] = loaded.metadata.get(
                "expert_training_status"
            )
            source["d2_segments"] = len(loaded.segment_offsets) - 1
            validation = validate_curated_episode(loaded)
            if not validation.passed:
                source["reasons"].append("D2_INVALID")
            report = _cleaning_report(loaded)
            confirmed = item.episode_id in confirmed_finish
            source["reasons"].extend(_source_reasons(loaded, report, takeover=dagger and hand_only, confirmed=confirmed))
            if hand_only:
                # How the takeover ended and who confirmed it, for the export's own account of its sources.
                source["takeover_finish"] = _takeover_finish(loaded) or None
                source["finish_confirmed_by"] = finish_confirmed_by(source["takeover_finish"], confirmed)
            origin = None
            if not source["reasons"]:
                origin = source_identity(loaded, report, takeover=dagger and hand_only)
                if dagger and hand_only:
                    # What the curator carried of the takeover's end is checked against the RAW episode
                    # itself, whose identity the line above has just compared with its record; a RAW
                    # episode archived elsewhere, against the cleaning report's record of that end.
                    problem = finish_problem(loaded, report)
                    if problem is not None:
                        source["reasons"].append(f"INPUT_INVALID: {problem}")
                source["source_dataset_status"] = origin["kind"]
            try:
                instruction = _task_instruction(loaded)
            except ValueError:
                source["reasons"].append("TASK_INSTRUCTION_MISSING")
                instruction = None

            report_path = quality / item.episode_id / "quality_report.json"
            mask_path = quality / item.episode_id / "quality_mask.npy"
            decision = evaluate_eligibility(
                item.episode_id,
                transition_count=loaded.transition_count,
                quality_report_path=report_path,
                quality_mask_path=mask_path,
            )
            if not decision.eligible:
                source["reasons"].append("D3_NOT_CLEAN")
            quality_report = json.loads(report_path.read_text())
            if (
                quality_report.get("transition_count") != loaded.transition_count
                or quality_report.get("clean_transition_count")
                != decision.clean_transition_count
            ):
                source["reasons"].append("D3_COUNT_MISMATCH")
            mask = np.load(mask_path, allow_pickle=False)

            if not source["reasons"]:
                rate = loaded.metadata.get("dataset_hz")
                if (
                    isinstance(rate, bool)
                    or not isinstance(rate, (float, int))
                    or not math.isfinite(rate)
                    or rate <= 0
                    or rate != int(rate)
                ):
                    source["reasons"].append("INVALID_DATASET_FPS")
                elif (
                    loaded.metadata.get("state_unit") != "rad"
                    or loaded.metadata.get("action_unit") != "rad"
                ):
                    source["reasons"].append("INVALID_PHYSICAL_UNIT")
                else:
                    derived = contiguous_runs(loaded.segment_offsets, mask)
                    if not derived:
                        source["reasons"].append("NO_CLEAN_CONTIGUOUS_RUN")
                    else:
                        fps_values.add(int(rate))
                        candidates.append(
                            {
                                "episode": loaded,
                                "source": source,
                                "instruction": instruction,
                                "derived": derived,
                                "mask_path": mask_path,
                                "report_path": report_path,
                                "origin": origin,
                            }
                        )
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            EligibilityError,
        ) as exc:
            source["reasons"].append(f"INPUT_INVALID: {exc}")

    if confirmed_finish:
        # The operator's confirmation is of takeovers that ended on an acknowledgement, and of nothing
        # else: a name that is not in the batch, or one of another end, stops the export here.
        by_id = {source["episode_id"]: source for source in sources}
        unknown = sorted(set(confirmed_finish) - set(by_id))
        if unknown:
            raise ValueError("CONFIRMED_FINISH_UNKNOWN_EPISODE: " + ", ".join(unknown))
        not_acknowledged = sorted(
            episode_id
            for episode_id in confirmed_finish
            if by_id[episode_id].get("finish_confirmed_by") != contract.FINISH_CONFIRMED_BY_OPERATOR
        )
        if not_acknowledged:
            raise ValueError(
                "CONFIRMED_FINISH_NOT_AN_ACKNOWLEDGED_END: the operator confirms the end of a takeover that ended "
                "on the session's confirmation and the backend's acknowledgement, not of: " + ", ".join(not_acknowledged)
            )

    if len(fps_values) > 1:
        raise ValueError("one export requires a consistent source FPS")

    splits = assign_splits(
        (candidate["source"]["episode_id"] for candidate in candidates), split_config
    )
    runs: list[dict] = []
    split_indices = {"train": 0, "val": 0}
    for candidate in candidates:
        loaded = candidate["episode"]
        source = candidate["source"]
        origin = candidate["origin"]
        source_id = source["episode_id"]
        split = splits[source_id]
        source.update(
            split=split,
            eligibility="ELIGIBLE",
            # Historical provenance label only; never a publication gate.
            training_use_status="INTEGRATION_ELIGIBLE_REVIEW_REQUIRED",
        )
        instruction = candidate["instruction"]
        instruction_hash = hashlib.sha256(instruction.encode("utf-8")).hexdigest()
        image_paths: set[Path] = set()
        for segment, number, start, end in candidate["derived"]:
            state, state_error = storage_vector(loaded.state[start:end])
            action, action_error = storage_vector(loaded.action[start:end])
            del state, action
            ticks = loaded.trajectory["source_tick_index"][start:end]
            if len(ticks) > 1 and not np.all(np.diff(ticks) == 1):
                raise ValueError("run is not contiguous on the source sampler timeline")
            images: dict[str, list[str]] = {}
            for key, role in CAMERAS.items():
                indices = loaded.trajectory[f"{role}_rgb_frame_index"][start:end]
                paths = [loaded.media.rgb_path(role, int(index)) for index in indices]
                images[key] = [str(path) for path in paths]
                for path in paths:
                    if path in image_paths:
                        continue
                    with Image.open(path) as image:
                        if image.mode != "RGB":
                            raise ValueError(f"source image must be RGB: {path}")
                        shape = [image.height, image.width, 3]
                    feature = {
                        "dtype": "video",
                        "shape": shape,
                        "names": ["height", "width", "channels"],
                    }
                    if key in features and features[key] != feature:
                        raise ValueError(f"inconsistent native resolution for {key}")
                    features[key] = feature
                    image_paths.add(path)
            runs.append(
                {
                    "lerobot_episode_index": split_indices[split],
                    "source_episode_id": source_id,
                    "source_segment_id": segment,
                    "source_run_number": number,
                    "source_start_index": start,
                    "source_end_index": end,
                    # Writer compatibility; the explicit fields above use [start, end).
                    "source_curated_start": start,
                    "source_curated_end": end - 1,
                    "transition_count": end - start,
                    "split": split,
                    "task_instruction": instruction,
                    "task_instruction_sha256": instruction_hash,
                    # The Curated episode's diagnostic status as before; a takeover's curated episode has
                    # none, and then says the kind of its RAW episode.
                    "source_dataset_status": loaded.metadata.get("source_dataset_status") or origin["kind"],
                    "expert_training_status": source["expert_training_status"],
                    "training_use_status": source["training_use_status"],
                    "curated_path": str(loaded.episode_dir),
                    "action_hand_domain": _action_hand_domain(loaded),
                    "episode_tags": episode_tags(loaded.metadata),
                    "images": images,
                    "camera_transforms": camera_export_transform_contract(),
                    "max_abs_state_cast_error": state_error,
                    "max_abs_action_cast_error": action_error,
                    # What the episode was cleaned from, and what names this run: every run states it, a
                    # demonstration as much as a takeover.
                    "source_raw_kind": origin["kind"],
                    "published_hand_domain": contract.PUBLISHED_HAND_DOMAIN,
                    # The order of the 17 joints in its vectors, named so that two datasets can be
                    # checked for the same one.
                    "joint_order": list(contract.JOINT_ORDER),
                }
                | source_run(source_id, start, end, instruction, origin["identity"],
                             finish_basis=(loaded.metadata.get("takeover_finish") or {}).get("finish_basis")
                             if dagger else None)
                | _row_identity(origin["identity"])
                # A test stand-in stays one wherever its rows go.
                | {key: value for key, value in loaded.metadata.items() if key == contract.STAND_IN_FIELD}
                | (
                    {
                        # The published provenance says where a DAgger run came from, and its
                        # hand state is canonical until the writer publishes it as SDK-user.
                        "label_contract": HAND_ONLY_CONTRACT,
                        "episode_source": loaded.metadata.get("episode_source"),
                        "input_source": loaded.metadata.get("input_source"),
                        "state_hand_domain": _state_hand_domain(loaded),
                        # What the state really is: a pi0.5-loop takeover's hand state is the last
                        # acknowledged command, the demonstrations' is measured feedback.
                        "state_representation": loaded.metadata.get("state_representation"),
                        "capture_source": loaded.metadata.get("capture_source"),
                        # What the source was: recorded on hardware, and which RAW episode it was cleaned
                        # from, bound to the exact cleaning result. Nothing has to reach the Hub to say so.
                        "hardware_execution": loaded.metadata.get("hardware_execution") is True,
                        "simulation": loaded.metadata.get("simulation"),
                        # How the takeover ended, as its RAW episode recorded it and the curator carried
                        # it, and who confirmed that end: the measurement, or -- where the deployment
                        # measured nothing -- the operator who watched it and is named as having confirmed
                        # it (the user's decision of 2026-12-21). The end alone is part of the run's key,
                        # so a row whose stated end is changed no longer names its key.
                        contract.FINISH_BASIS: (loaded.metadata.get("takeover_finish") or {}).get("finish_basis"),
                        contract.FINISH_CONFIRMED: (loaded.metadata.get("takeover_finish") or {}).get(
                            "physical_confirmation"),
                        "finish_physical_confirmation_state": (loaded.metadata.get("takeover_finish") or {}).get(
                            "physical_confirmation_state"),
                        contract.FINISH_CONFIRMED_BY: source["finish_confirmed_by"],
                        # The curated episode this run was exported from, by content, and the quality
                        # decision that admitted it.
                        "cleaning_report_sha256": hashlib.sha256(
                            (loaded.episode_dir / "cleaning_report.json").read_bytes()
                        ).hexdigest(),
                        "curated_metadata_sha256": hashlib.sha256(
                            (loaded.episode_dir / "metadata.json").read_bytes()
                        ).hexdigest(),
                        "curated_trajectory_sha256": hashlib.sha256(
                            (loaded.episode_dir / "trajectory.npz").read_bytes()
                        ).hexdigest(),
                    }
                    if dagger
                    else {}
                )
            )
            split_indices[split] += 1
        source["selected_transitions"] = sum(
            end - start for _, _, start, end in candidate["derived"]
        )
        source["export_runs"] = len(candidate["derived"])
        for path in sorted(image_paths | {loaded.episode_dir / "trajectory.npz"}):
            stat = path.stat()
            identities.append(
                [str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
            )
        for path in (
            loaded.episode_dir / "metadata.json",
            candidate["report_path"],
            candidate["mask_path"],
        ):
            identities.append(
                [str(path), hashlib.sha256(path.read_bytes()).hexdigest()]
            )

    # One identity for the batch: the sources it holds, by key. A later batch that only adds sources is
    # told apart from one that changed them, and re-exporting a batch gives the same identity.
    keys = [run["source_run_key"] for run in runs if run["source_run_key"] is not None]
    batch = hashlib.sha256(json.dumps(sorted(keys), sort_keys=True).encode()).hexdigest()
    for run in runs:
        run["export_batch_sha256"] = batch
    takeover_runs = [run for run in runs if run.get("label_contract") == HAND_ONLY_CONTRACT]
    problems = contract.dataset_problems(
        takeover_runs, actual_lengths=[run["transition_count"] for run in takeover_runs]
    ) if takeover_runs else []
    named = [run for run in runs if run["source_run_key"] is not None]
    problems += [
        f"rows {first} and {index} are the same source run"
        for index, run in enumerate(named)
        for first, other in enumerate(named[:index])
        if other["source_run_key"] == run["source_run_key"]
    ]
    if problems:
        raise ValueError("the plan breaks the source contract: " + "; ".join(problems))
    for run in runs:
        if run["export_run_id"] is None:
            # A demonstration whose RAW is gone and that recorded no identity keeps the old name; the merge
            # refuses it as an incoming source that states no identity.
            run["export_run_id"] = (
                f"{run['source_episode_id']}__segment_{run['source_segment_id']:03d}__run_{run['source_run_number']:03d}"
            )
    plan = {
        "schema_name": "vla_lerobot_export",
        "schema_version": 1,
        "source_mode": "DIRECT_D2_D3",
        "input_roots": {"curated": str(curated), "quality": str(quality)},
        "episode": episode,
        "split_config": {
            "validation_fraction": split_config.validation_fraction,
            "seed": split_config.seed,
        },
        "dataset_name": dataset_name,
        "codebase_version": CODEBASE_VERSION,
        "features": features,
        "fps": next(iter(fps_values), None),
        "camera_names": list(CAMERAS),
        "camera_transforms": camera_export_transform_contract(),
        "sources": sources,
        "runs": runs,
        "source_identities": identities,
    }
    plan["fingerprint"] = hashlib.sha256(
        json.dumps(plan, sort_keys=True).encode()
    ).hexdigest()
    return plan


def make_plan(manifest_root: str | Path, dataset_name: str = "vla-local") -> dict:
    root = Path(manifest_root).resolve()
    _validate_dataset_name(dataset_name)
    checked = validate_training_manifest(root)
    if not checked.passed:
        raise ValueError(f"invalid training manifest: {checked.errors}")
    rows = [
        json.loads(line)
        for line in (root / "episodes.jsonl").read_text().splitlines()
        if line.strip()
    ]
    manifest_summary = json.loads((root / "dataset_manifest_summary.json").read_text())
    features = {
        "observation.state": {"dtype": "float32", "shape": [17], "names": ["state"]},
        "action": {"dtype": "float32", "shape": [17], "names": ["action"]},
    }
    runs, fps_values, source_map, identities = [], set(), {}, []
    split_indices = {"train": 0, "val": 0}
    for row in rows:
        episode = CuratedEpisode.load(row["curated_path"])
        if episode.metadata.get("label_contract") == "hand_only_v1":
            raise ValueError(
                "hand_only_v1 cannot enter the standard unmasked LeRobot export"
            )
        rate = episode.metadata.get("dataset_hz")
        if (
            isinstance(rate, bool)
            or not isinstance(rate, (float, int))
            or not math.isfinite(rate)
            or rate <= 0
            or rate != int(rate)
        ):
            raise ValueError(
                "Curated dataset_hz must specify a positive integer FPS; no fallback"
            )
        fps_values.add(int(rate))
        if (
            episode.metadata.get("state_unit") != "rad"
            or episode.metadata.get("action_unit") != "rad"
        ):
            raise ValueError("state/action units must remain rad")
        mask = np.load(row["training_transition_mask_path"], allow_pickle=False)
        semantic_segment_id = row.get("semantic_segment_id")
        if semantic_segment_id is not None:
            start, end = row["start_curated_index"], row["end_curated_index"]
            if not (0 <= start < end <= episode.transition_count) or not bool(
                mask[start:end].all()
            ):
                raise ValueError("semantic segment is outside the D3 clean mask")
            matches = [
                number
                for number, (left, right) in enumerate(
                    pairwise(episode.segment_offsets)
                )
                if left <= start < end <= right
            ]
            if len(matches) != 1:
                raise ValueError("semantic segment crosses a D2 physical boundary")
            derived = [(matches[0], 0, start, end)]
        else:
            derived = contiguous_runs(episode.segment_offsets, mask)
        if (
            sum(end - start for _, _, start, end in derived)
            != row["transition_count_selected"]
        ):
            raise ValueError("run accounting differs from manifest selection")
        source_id = row.get("source_episode_id", row["episode_id"])
        source = source_map.setdefault(
            source_id,
            {
                "episode_id": source_id,
                "split": row["split"],
                "d2_segments": len(episode.segment_offsets) - 1,
                "selected_transitions": 0,
                "export_runs": 0,
                "source_dataset_status": episode.metadata.get("source_dataset_status"),
                "training_use_status": (
                    "NOT_FOR_REAL_MODEL_TRAINING"
                    if episode.metadata.get("source_dataset_status")
                    == "SYNTHETIC_TEST_ONLY"
                    else "TRAINING_ELIGIBLE_SOURCE"
                ),
            },
        )
        if source["split"] != row["split"]:
            raise ValueError("semantic segments from one source cross train/val split")
        source["selected_transitions"] += row["transition_count_selected"]
        source["export_runs"] += len(derived)
        # Lightweight identities plus headers, not another full image-byte hash.
        image_paths = set()
        for segment, number, start, end in derived:
            state, state_error = storage_vector(episode.state[start:end])
            action, action_error = storage_vector(episode.action[start:end])
            del state, action
            ticks = episode.trajectory["source_tick_index"][start:end]
            if len(ticks) > 1 and not np.all(np.diff(ticks) == 1):
                raise ValueError("run is not contiguous on the source sampler timeline")
            images = {}
            for key, role in CAMERAS.items():
                indices = episode.trajectory[f"{role}_rgb_frame_index"][start:end]
                paths = [episode.media.rgb_path(role, int(i)) for i in indices]
                images[key] = [str(p) for p in paths]
                for path in paths:
                    if path in image_paths:
                        continue
                    with Image.open(path) as image:
                        if image.mode != "RGB":
                            raise ValueError(f"source image must be RGB: {path}")
                        shape = [image.height, image.width, 3]
                    feature = {
                        "dtype": "video",
                        "shape": shape,
                        "names": ["height", "width", "channels"],
                    }
                    if key in features and features[key] != feature:
                        raise ValueError(f"inconsistent native resolution for {key}")
                    features[key] = feature
                    image_paths.add(path)
            split = row["split"]
            runs.append(
                {
                    "lerobot_episode_index": split_indices[split],
                    "export_run_id": (
                        row.get("training_unit_id")
                        or f"{row['episode_id']}__segment_{segment:03d}__run_{number:03d}"
                    ),
                    "source_episode_id": source_id,
                    "source_segment_id": segment,
                    "semantic_segment_id": semantic_segment_id,
                    "episode_task": row.get("episode_task"),
                    "episode_task_model_instruction": row.get(
                        "episode_task_model_instruction"
                    ),
                    "episode_task_verification_status": row.get(
                        "episode_task_verification_status"
                    ),
                    "training_use_status": source["training_use_status"],
                    "source_curated_start": start,
                    "source_curated_end": end - 1,
                    "transition_count": end - start,
                    "split": split,
                    "final_instruction": row["final_instruction"],
                    "curated_path": str(episode.episode_dir),
                    "action_hand_domain": _action_hand_domain(episode),
                    "joint_order": list(contract.JOINT_ORDER),
                    "episode_tags": episode_tags(episode.metadata),
                    "images": images,
                    "camera_transforms": camera_export_transform_contract(),
                    "max_abs_state_cast_error": state_error,
                    "max_abs_action_cast_error": action_error,
                }
            )
            split_indices[split] += 1
        for path in sorted(image_paths | {episode.episode_dir / "trajectory.npz"}):
            stat = path.stat()
            identities.append(
                [str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
            )
        for path in (
            episode.episode_dir / "metadata.json",
            Path(row["training_transition_mask_path"]),
        ):
            identities.append(
                [str(path), hashlib.sha256(path.read_bytes()).hexdigest()]
            )
    if len(fps_values) > 1:
        raise ValueError("one export requires a consistent source FPS")
    plan = {
        "schema_name": "vla_lerobot_export",
        "schema_version": 1,
        "manifest_root": str(root),
        "manifest_schema_version": manifest_summary["schema_version"],
        "input_roots": manifest_summary["input_roots"],
        "dataset_name": dataset_name,
        "codebase_version": CODEBASE_VERSION,
        "features": features,
        "fps": next(iter(fps_values), None),
        "camera_names": list(CAMERAS),
        "camera_transforms": camera_export_transform_contract(),
        "sources": [source_map[key] for key in sorted(source_map)],
        "runs": runs,
        "manifest_hashes": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in OUTPUT_FILES
        },
        "source_identities": identities,
    }
    plan["fingerprint"] = hashlib.sha256(
        json.dumps(plan, sort_keys=True).encode()
    ).hexdigest()
    return plan


def plan_summary(plan: dict) -> dict:
    direct = plan.get("source_mode") == "DIRECT_D2_D3"
    return {
        "source_episodes": len(plan["sources"]),
        "source_episodes_discovered": len(plan["sources"]),
        "eligible_source_episodes": sum(
            source.get("eligibility") == "ELIGIBLE" for source in plan["sources"]
        )
        if direct
        else len(plan["sources"]),
        "export_runs": len(plan["runs"]),
        "clean_runs_generated": len(plan["runs"]),
        "rejected_runs": 0,
        "minimum_run_length": None,
        "short_runs_rejected": 0,
        **{
            f"{split}_source_episodes": sum(
                s["split"] == split for s in plan["sources"]
            )
            for split in ("train", "val")
        },
        **{
            f"{split}_export_runs": sum(r["split"] == split for r in plan["runs"])
            for split in ("train", "val")
        },
        "selected_transitions": sum(r["transition_count"] for r in plan["runs"]),
        "camera_features": plan["camera_names"],
        "camera_transforms": plan["camera_transforms"],
        "state_action_shape": [17],
        # A standard plan is byte-identical to what it was before DAgger existed; only a DAgger
        # plan carries the mask feature, and that is what tells the two apart.
        "kind": "dagger" if MASK_FEATURE in plan["features"] else "standard",
        # Of a DAgger batch: the takeovers exported because the operator who watched them confirmed
        # their end by hand. A standard plan says nothing of it and is as it was.
        **(
            {
                "operator_confirmed_source_episodes": sum(
                    source.get("finish_confirmed_by") == contract.FINISH_CONFIRMED_BY_OPERATOR
                    for source in plan["sources"]
                )
            }
            if MASK_FEATURE in plan["features"]
            else {}
        ),
        "task_count": len(
            {
                r.get("task_instruction", r.get("final_instruction"))
                for r in plan["runs"]
            }
        ),
        "excluded_source_episodes": sum(
            s.get("eligibility") == "EXCLUDED" for s in plan["sources"]
        ),
        "synthetic_source_episodes_excluded": sum(
            "SYNTHETIC_TEST_ONLY" in s.get("reasons", []) for s in plan["sources"]
        ),
        "missing_task_source_episodes_excluded": sum(
            "TASK_INSTRUCTION_MISSING" in s.get("reasons", []) for s in plan["sources"]
        ),
        "fps": plan["fps"],
        "fingerprint": plan["fingerprint"],
    }
