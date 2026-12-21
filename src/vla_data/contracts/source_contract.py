"""The source contract of a real-robot hand takeover, in one text kept by three repositories.

The same file is kept, byte for byte, where a takeover's source facts are written down (AVP-SG100, whose
curator cleans the RAW episode), where they are exported and published (data-engineering) and where they are
read for training (OpenPI). The three do not import one another, so each keeps its own copy; the copies are
held to one meaning by the cross-repository vectors, ``source_contract_vectors.json``, which every copy must
pass in its own interpreter. Change the text in the three repositories together.

What the contract says of one provenance row, the record a published dataset keeps of one episode:

* it is a hand-only takeover: the policy kept the arm while a person wearing the glove drove the hand, inside
  the pi0.5 loop;
* it ran on hardware;
* it was cleaned from a captured RAW episode, named by its kind, from an allow list, and by the digest of
  its content;
* the rows it took from that episode are a non-empty range as long as the episode it became, and no two
  episodes take the same row of one RAW episode;
* its cameras' images went through the one transform the exporter applies, which the row states;
* how its takeover ended: with its Mode 2 confirmed by a measured hand posture (``finish_basis``), or --
  where nothing in the deployment could measure the posture -- on the session's own confirmation and the
  backend's acknowledgement, and then only because the operator who watched the takeover confirmed its
  end by hand (``finish_confirmed_by``; the user's decision of 2026-12-21). The row states the end as it
  was recorded and who confirmed it; no row of a published dataset says it was measured when it was not;
* it is no test stand-in.

A digest shows that content is what it was when the digest was taken. It cannot show that hardware ran.
Nothing here roots a real capture's identity anywhere; until something does, publishing real takeovers
stays blocked, and no reader claims to tell a deliberate forgery from a capture.

Every check names all the problems it finds, as strings, and raises nothing. A problem begins with the field
it is about.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re

CONTRACT_NAME = "g7_hand_takeover_source"
CONTRACT_VERSION = 5

LABEL_CONTRACT = "hand_only_v1"
EPISODE_SOURCE = "online_takeover"
INPUT_SOURCE = "glove"
CAPTURE_SOURCE = "pi05_g7_dagger"
EPISODE_TAG = "dagger"
STATE_REPRESENTATION = "RM65_MEASURED_FEEDBACK__SG100_ACKNOWLEDGED_COMMAND"
# Where the hand part of a takeover's vectors lives. The curated episode keeps the state in canonical angles
# and the pi0.5 loop's command in SDK-user angles; the published dataset is SDK-user in both, which the
# writer gets by turning a canonical state once.
STATE_HAND_DOMAIN = "canonical_rad"
ACTION_HAND_DOMAIN = "sdk_user_rad"
PUBLISHED_HAND_DOMAIN = "sdk_user_rad"

# The RAW kinds a real capture is recorded under. An allow list: a kind not named here is refused whatever
# else it says, so that no spelling of "synthetic" has to be anticipated.
CAPTURED_RAW_KINDS = ("RAW_CAPTURE_QUARANTINED",)

# How a takeover ended, as its RAW episode records it under this name. ``measured_posture``: a measured hand
# posture confirmed the hand at Mode 2. ``session_confirmation_and_backend_acknowledgement``: nothing in the
# deployment measured the posture, and the takeover ended on the session's own confirmation that the hand went
# to Mode 2 and on the backend's acknowledgement of that one request. Such a takeover is kept, complete and
# traceable, in the RAW episode and in the curated episode made from it. It is training data only because the
# operator who watched it confirms its end by hand (the user's decision of 2026-12-21), and the row then says
# both: the end as it was recorded, and who confirmed it. No row states it was measured when it was not.
FINISH_BASIS = "finish_basis"
FINISH_BASIS_MEASURED = "measured_posture"
FINISH_BASIS_ACKNOWLEDGED = "session_confirmation_and_backend_acknowledgement"
FINISH_BASIS_TRAINING = (FINISH_BASIS_MEASURED, FINISH_BASIS_ACKNOWLEDGED)
# What a row says of the measurement itself: that it confirmed the hand at Mode 2. A row that names a
# measured posture and does not say the measurement confirmed it contradicts itself; one that names an
# acknowledgement says nothing of a measurement, as there was none.
FINISH_CONFIRMED = "finish_physical_confirmation"
# Who confirmed the end of a takeover: the measurement, or -- where there was none -- the operator who
# watched it.
FINISH_CONFIRMED_BY = "finish_confirmed_by"
FINISH_CONFIRMED_BY_MEASUREMENT = "measurement"
FINISH_CONFIRMED_BY_OPERATOR = "operator"
FINISH_MEASURED = (
    "a real-robot takeover must have ended with its Mode 2 confirmed by a measured hand posture, or on the "
    "session's confirmation and an acknowledgement that the operator who watched it confirmed by hand"
)
FINISH_BY_OPERATOR_SAID = (
    "a takeover that ended on the session's confirmation and an acknowledgement is training data only when "
    "the operator who watched it confirms its end by hand"
)

# What a test stand-in carries so that nothing mistakes it for a capture. It is written by test adapters
# only; production code carries it along and refuses it.
STAND_IN_FIELD = "synthetic_stand_in"
STAND_IN_KIND = "synthetic_stand_in"
STAND_IN_KEYS = ("kind", "test", "fixture")

CAMERA_ROLES = ("head", "wrist")
CAMERA_TRANSFORM_KEYS = ("rotation_deg", "stage", "reason")
CAMERA_QUARTER_TURNS = (0, 90, 180, 270)
CAMERA_EXPORT_TRANSFORMS = {
    "head": {"rotation_deg": 0, "stage": "lerobot_export", "reason": "identity"},
    "wrist": {"rotation_deg": 180, "stage": "lerobot_export", "reason": "fixed_camera_mount_orientation"},
}

# The order of the 17 physical joints in every state and action vector: the RM65's six joints, then the
# SG100's eleven. A provenance row may name it (``joint_order``), which is how a takeover dataset and a base
# dataset are checked for the same order; a row that names it must name this one.
JOINT_ORDER = (
    "rm65_joint1",
    "rm65_joint2",
    "rm65_joint3",
    "rm65_joint4",
    "rm65_joint5",
    "rm65_joint6",
    "thumb_j1",
    "thumb_j2",
    "thumb_j3",
    "index_j1",
    "index_j2",
    "index_j3",
    "middle_j1",
    "middle_j2",
    "little_j1",
    "little_j2",
    "little_j3",
)

# The identity of a run: the RAW episode by content, which of its rows, and the task it was recorded for.
EXPORT_RUN_ID_PREFIX = "srcrun_"
# The identity runs were given before this contract; kept for sources that are already published.
LEGACY_EXPORT_RUN_ID = re.compile(r"episode_[0-9]{6}__segment_[0-9]{3}__run_[0-9]{3}")
_HEX64 = re.compile(r"[0-9a-f]{64}")

# What every takeover row states, by field: the one value each has.
EXACT = {
    "label_contract": LABEL_CONTRACT,
    "episode_source": EPISODE_SOURCE,
    "input_source": INPUT_SOURCE,
    "capture_source": CAPTURE_SOURCE,
    "state_representation": STATE_REPRESENTATION,
    "state_hand_domain": STATE_HAND_DOMAIN,
    "action_hand_domain": ACTION_HAND_DOMAIN,
}
FINISH_CONFIRMED_SAID = (
    "a row whose takeover ended on a measured posture must say that the measurement confirmed the hand at Mode 2"
)
# The fields one dataset states once.
ONE_CAPTURE = (*EXACT, "camera_transforms")

TAKEOVER = "a real-robot takeover must be glove takeovers recorded on hardware"
CAPTURED = "a real-robot takeover must be cleaned from a captured RAW episode"


def is_sha256(value) -> bool:
    """A SHA-256 digest: 64 lowercase hexadecimal characters."""
    return isinstance(value, str) and _HEX64.fullmatch(value) is not None


def task_digest(task) -> str:
    return hashlib.sha256(str(task).encode("utf-8")).hexdigest()


def source_run_key(
    *, source_raw_sha256, source_episode_id, source_start_index, source_end_index, task_sha256, finish_basis=None
) -> str:
    """The identity of one run: the content of the RAW episode it was cleaned from, which of its rows it
    took, the task that episode was recorded for, and -- for a takeover, which states it -- how the
    takeover ended.

    Two batches may both start at ``episode_000000``; recorded differently, they are different sources and
    get different keys. The same recording exported again gets the same key, whatever episode number it
    carries this time. Nothing local to one machine, no path and no date, enters it. ``finish_basis`` is
    part of a takeover's key: a row whose stated end is changed afterwards no longer names its own key.
    A source that states none (a demonstration) keeps the key it always had.
    """
    identity = {
        "source_raw_sha256": source_raw_sha256,
        "source_episode_id": source_episode_id,
        "source_start_index": source_start_index,
        "source_end_index": source_end_index,
        "task_instruction_sha256": task_sha256,
    }
    if finish_basis is not None:
        identity["finish_basis"] = finish_basis
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def export_run_id(key: str) -> str:
    """The run id of a source under this contract."""
    return EXPORT_RUN_ID_PREFIX + key


def is_stable_export_run_id(value) -> bool:
    return (
        isinstance(value, str)
        and value.startswith(EXPORT_RUN_ID_PREFIX)
        and is_sha256(value[len(EXPORT_RUN_ID_PREFIX) :])
    )


def is_legacy_export_run_id(value) -> bool:
    return isinstance(value, str) and LEGACY_EXPORT_RUN_ID.fullmatch(value) is not None


def stand_in(record) -> bool:
    """Whether a record of any stage (RAW metadata, curated metadata, cleaning report, provenance row) is a
    test stand-in."""
    return isinstance(record, dict) and record.get(STAND_IN_FIELD) is not None


def stand_in_problems(record) -> list[str]:
    """A record that is a stand-in is named as one; a marker that is there but says nothing is a problem too."""
    if not isinstance(record, dict) or STAND_IN_FIELD not in record:
        return []
    marker = record[STAND_IN_FIELD]
    if (
        not isinstance(marker, dict)
        or marker.get("kind") != STAND_IN_KIND
        or any(not isinstance(marker.get(key), str) or not marker[key].strip() for key in STAND_IN_KEYS)
    ):
        return [f"{STAND_IN_FIELD}: present but not a record naming its kind, test and fixture"]
    return [f"{STAND_IN_FIELD}: a test stand-in ({marker['test']} / {marker['fixture']}) is never a real-robot source"]


def camera_transform_problems(value) -> list[str]:
    """A camera contract states, for each of the two cameras, a quarter turn, the stage it is applied at and
    a reason. Nothing else is a camera contract; ``None`` least of all."""
    if value is None:
        return ["camera_transforms: missing; a dataset that does not say which way round its cameras were exported"]
    if not isinstance(value, dict) or set(value) != set(CAMERA_ROLES):
        return [f"camera_transforms: must state exactly the cameras {list(CAMERA_ROLES)}"]
    problems = []
    for role in CAMERA_ROLES:
        entry = value[role]
        if not isinstance(entry, dict) or set(entry) != set(CAMERA_TRANSFORM_KEYS):
            problems.append(f"camera_transforms.{role}: must state exactly {list(CAMERA_TRANSFORM_KEYS)}")
            continue
        turn = entry["rotation_deg"]
        if isinstance(turn, bool) or not isinstance(turn, int) or turn not in CAMERA_QUARTER_TURNS:
            problems.append(
                f"camera_transforms.{role}.rotation_deg: must be one of {list(CAMERA_QUARTER_TURNS)}, got {turn!r}"
            )
        problems.extend(
            f"camera_transforms.{role}.{key}: must be a non-empty string"
            for key in ("stage", "reason")
            if not isinstance(entry[key], str) or not entry[key].strip()
        )
    return problems


def camera_pairing_problems(takeover, base) -> list[str]:
    """Whether a takeover dataset and a base dataset were exported the same way round. Both must state a
    camera contract and the two must be the same: two missing contracts are equal to each other and are not
    a pair."""
    problems = [f"takeover {problem}" for problem in camera_transform_problems(takeover)]
    problems += [f"base {problem}" for problem in camera_transform_problems(base)]
    if problems:
        return problems
    if takeover != base:
        return ["the base dataset's camera transform differs from the takeover dataset's; they are not a pair"]
    return []


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _empty(value) -> bool:
    return value is None or value in ("", [], {})


def finish_problems(row) -> list[str]:
    """What one row states of how its takeover ended and of who confirmed that end, and whether it contradicts
    itself. ``finish_basis`` is the end as the RAW episode recorded it; it is one of two.

    A measured posture must be said to have confirmed the hand at Mode 2 (``finish_physical_confirmation`` is
    True), and is not confirmed by hand. An acknowledgement states that no measurement confirmed the end --
    ``finish_physical_confirmation`` is None or False, as there was no measurement -- and is training data
    only when the operator who watched the takeover confirmed its end by hand (``finish_confirmed_by``). A
    row that states no end, or another one, names none of the two.
    """
    if not isinstance(row, dict):
        return []
    basis = row.get(FINISH_BASIS)
    confirmed = row.get(FINISH_CONFIRMED)
    by = row.get(FINISH_CONFIRMED_BY)
    if _empty(basis):
        return [f"{FINISH_BASIS}: missing or empty; {FINISH_MEASURED}"]
    if basis not in FINISH_BASIS_TRAINING:
        return [f"{FINISH_BASIS}: must be one of {list(FINISH_BASIS_TRAINING)}, got {basis!r}; {FINISH_MEASURED}"]
    problems = []
    if basis == FINISH_BASIS_MEASURED:
        if confirmed is None:
            problems.append(f"{FINISH_CONFIRMED}: missing or empty; {FINISH_CONFIRMED_SAID}")
        elif confirmed is not True:
            problems.append(f"{FINISH_CONFIRMED}: must be True, got {confirmed!r}; {FINISH_CONFIRMED_SAID}")
        if by is not None and by != FINISH_CONFIRMED_BY_MEASUREMENT:
            problems.append(f"{FINISH_CONFIRMED_BY}: must be {FINISH_CONFIRMED_BY_MEASUREMENT!r} or empty, got {by!r}")
    else:
        # Nothing measured this end: the row says so by saying nothing (None), or by False.
        if confirmed is not None and confirmed is not False:
            problems.append(
                f"{FINISH_CONFIRMED}: must be empty or False; no measurement confirmed this takeover's end, got {confirmed!r}"
            )
        if by != FINISH_CONFIRMED_BY_OPERATOR:
            shown = "missing or empty" if _empty(by) else f"got {by!r}"
            problems.append(
                f"{FINISH_CONFIRMED_BY}: {shown}; {FINISH_BY_OPERATOR_SAID} ({FINISH_CONFIRMED_BY_OPERATOR!r})"
            )
    return problems


def row_problems(row, *, actual_length=None) -> list[str]:
    """What one provenance row must say, and whether it contradicts itself.

    ``actual_length`` is the number of rows the episode became; a run must be exactly as long.
    """
    if not isinstance(row, dict):
        return [f"row: must be an object, got {type(row).__name__}"]
    problems = stand_in_problems(row)
    for field, expected in EXACT.items():
        value = row.get(field)
        said = TAKEOVER
        if _empty(value):
            problems.append(f"{field}: missing or empty; {said}")
        elif type(value) is not type(expected) or value != expected:
            problems.append(f"{field}: must be {expected!r}, got {value!r}; {said}")
    for field, expected in (("hardware_execution", True), ("simulation", False)):
        value = row.get(field)
        if value is None:
            problems.append(f"{field}: missing or empty; {TAKEOVER}")
        elif value is not expected:
            problems.append(f"{field}: must be {expected}, got {value!r}; {TAKEOVER}")
    problems += finish_problems(row)
    tags = row.get("episode_tags")
    if (
        not isinstance(tags, list | tuple)
        or not tags
        or any(not isinstance(tag, str) or not tag.strip() for tag in tags)
        or EPISODE_TAG not in tags
    ):
        problems.append(f"episode_tags: must list {EPISODE_TAG!r}, got {tags!r}; {TAKEOVER}")
    kind = row.get("source_raw_kind")
    if _empty(kind):
        problems.append(
            f"source_raw_kind: missing or empty; must name a captured RAW kind, one of {list(CAPTURED_RAW_KINDS)}; {CAPTURED}"
        )
    elif not isinstance(kind, str) or kind not in CAPTURED_RAW_KINDS:
        problems.append(
            f"source_raw_kind: must be a captured RAW kind, one of {list(CAPTURED_RAW_KINDS)}, got {kind!r}"
        )
    stated = row.get("source_dataset_status")
    if not _empty(stated) and stated != kind:
        problems.append(f"source_dataset_status: says {stated!r} where source_raw_kind says {kind!r}")
    for field in ("source_raw_sha256", "export_batch_sha256", "task_instruction_sha256"):
        if not is_sha256(row.get(field)):
            problems.append(f"{field}: must be a SHA-256 content digest, 64 lowercase hex characters; {CAPTURED}")
    task = row.get("task_instruction")
    if not isinstance(task, str) or not task.strip():
        problems.append("task_instruction: missing or empty")
    elif is_sha256(row.get("task_instruction_sha256")) and row["task_instruction_sha256"] != task_digest(task):
        problems.append("task_instruction_sha256: is not the digest of task_instruction")
    episode = row.get("source_episode_id")
    if not isinstance(episode, str) or not episode.strip():
        problems.append(f"source_episode_id: missing or empty; {CAPTURED}")

    start, end, count = row.get("source_start_index"), row.get("source_end_index"), row.get("transition_count")
    if not _is_int(start) or not _is_int(end):
        problems.append("source_start_index/source_end_index: must be integers")
    else:
        if start < 0:
            problems.append("source_start_index: must not be negative")
        if end <= start:
            problems.append("source_start_index/source_end_index: the range must be non-empty and increasing")
        elif count is not None and (not _is_int(count) or count != end - start):
            problems.append("transition_count: must be the length of the source range")
        elif actual_length is not None and end - start != actual_length:
            problems.append(
                f"source_start_index/source_end_index: the range is {end - start} rows, the episode has {actual_length}"
            )
    # A contract that is well formed but is not the one this exporter applies describes another dataset.
    transforms = row.get("camera_transforms")
    transform_problems = camera_transform_problems(transforms)
    problems += transform_problems
    if not transform_problems and transforms != CAMERA_EXPORT_TRANSFORMS:
        problems.append(
            "camera_transforms: not the transform this exporter applies "
            f"({json.dumps(CAMERA_EXPORT_TRANSFORMS, sort_keys=True)}); rebuild the source with this exporter"
        )

    if "joint_order" in row and row["joint_order"] != list(JOINT_ORDER):
        problems.append(
            f"joint_order: must be the 17 joints in their physical order {list(JOINT_ORDER)}, got {row['joint_order']!r}"
        )

    # The identity of the run, and that its id and key say the same thing as its fields.
    problems += _identity_problems(row)
    return problems


def _row_task_digest(row) -> str | None:
    """The digest of the task the RAW episode was recorded for: stated as such when the published task was
    corrected, else the row's own task."""
    original = row.get("source_original_task_sha256")
    if is_sha256(original):
        return original
    return row["task_instruction_sha256"] if is_sha256(row.get("task_instruction_sha256")) else None


def computed_source_run_key(row) -> str | None:
    """The key a row's own fields add up to, or None when they do not add up to one."""
    digest = row.get("source_raw_sha256")
    task_sha256 = _row_task_digest(row)
    episode = row.get("source_episode_id")
    if not is_sha256(digest) or task_sha256 is None or not isinstance(episode, str) or not episode:
        return None
    if not _is_int(row.get("source_start_index")) or not _is_int(row.get("source_end_index")):
        return None
    return source_run_key(
        source_raw_sha256=digest,
        source_episode_id=episode,
        source_start_index=row["source_start_index"],
        source_end_index=row["source_end_index"],
        task_sha256=task_sha256,
        finish_basis=row.get(FINISH_BASIS),
    )


def _identity_problems(row) -> list[str]:
    problems = []
    run = row.get("export_run_id")
    stable = is_stable_export_run_id(run)
    if not stable and not is_legacy_export_run_id(run):
        problems.append(
            f"export_run_id: must be {EXPORT_RUN_ID_PREFIX} followed by the source run key "
            f"(got {run!r}); sources published before this contract keep episode_XXXXXX__segment_XXX__run_XXX"
        )
    key = computed_source_run_key(row)
    stored = row.get("source_run_key")
    if stored is not None and not is_sha256(stored):
        problems.append("source_run_key: must be a SHA-256 content digest, 64 lowercase hex characters")
    elif stored is not None and key is not None and stored != key:
        problems.append("source_run_key: differs from what the row's own source fields add up to")
    if stable:
        if stored is None:
            problems.append("source_run_key: a run named under this contract must state its source run key")
        elif stored != run[len(EXPORT_RUN_ID_PREFIX) :]:
            problems.append("export_run_id: does not name the row's own source run key")
        if row.get("published_hand_domain") != PUBLISHED_HAND_DOMAIN:
            problems.append(
                f"published_hand_domain: must be {PUBLISHED_HAND_DOMAIN!r}, got {row.get('published_hand_domain')!r}; "
                "a run named under this contract states the domain its hand vectors are published in"
            )
    return problems


def dataset_problems(rows, *, actual_lengths=None) -> list[str]:
    """What the rows of one dataset must say together: each row passes on its own, no two share a run id, no
    two take the same row of one RAW episode, and the dataset is one capture."""
    if not isinstance(rows, list) or not rows:
        return ["dataset: source provenance must not be empty"]
    problems = []
    runs: dict[str, int] = {}
    ranges: dict[str, list[tuple[int, int, int]]] = {}
    for index, row in enumerate(rows):
        length = actual_lengths[index] if actual_lengths is not None else None
        problems += row_problems(row, actual_length=length)
        if not isinstance(row, dict):
            continue
        run = row.get("export_run_id")
        if isinstance(run, str) and run:
            if run in runs:
                problems.append(f"export_run_id: rows {runs[run]} and {index} must have distinct export run ids")
            runs[run] = index
        digest = row.get("source_raw_sha256")
        if is_sha256(digest) and _is_int(row.get("source_start_index")) and _is_int(row.get("source_end_index")):
            for other, start, end in ranges.get(digest, []):
                if row["source_start_index"] < end and start < row["source_end_index"]:
                    problems.append(
                        f"source_raw_sha256: rows {other} and {index} must not cover the same rows of one RAW episode"
                    )
            ranges.setdefault(digest, []).append((index, row["source_start_index"], row["source_end_index"]))
    stated = {
        field: {json.dumps(row.get(field), sort_keys=True) for row in rows if isinstance(row, dict)}
        for field in ONE_CAPTURE
    }
    if any(len(values) > 1 for values in stated.values()):
        differing = [field for field, values in stated.items() if len(values) > 1]
        problems.append(f"{', '.join(differing)}: a dataset must state one capture for the whole dataset")
    return problems


def content_digest(columns) -> str:
    """The digest of one episode's stored columns, each a list of values, in the order given.

    It covers what training reads of an episode: its state, its action and its labels. Readers in the three
    repositories compute it the same way, from the same stored values, so that the digest a dataset records
    of an episode is the digest a trainer finds there.
    """
    digest = hashlib.sha256()
    for name, values in columns.items():
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(json.dumps(values, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


# ---- The identity of a RAW episode -------------------------------------------------------------------------
#
# A RAW episode is three things: its arrays (``episode_XXXXXX.npz``), the metadata beside its media and its
# media (``episode_XXXXXX_media/``). Its identity is the digest of each, taken once and then carried: written
# when the recording completes when the recorder does so, else taken by the first reader, the curator, and
# kept in the cleaning report. Every later step that still finds the RAW compares; none recomputes in place
# of a recorded identity, so that a changed RAW is a refusal and never a new identity that passes as the old.

RAW_IDENTITY_VERSION = 1
RAW_IDENTITY_STAGES = ("recording", "first_read")
RAW_ARRAYS = "raw_sha256"
RAW_MEDIA = "media_sha256"
RAW_METADATA = "metadata_sha256"
RAW_MEDIA_METADATA = "metadata.json"


def file_digest(path) -> str:
    """The SHA-256 of a file's bytes, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_digest(root) -> str:
    """The SHA-256 of a directory's content: every file's relative path and digest, in path order. The
    names are part of it, so two media directories with the same frames under different names differ."""
    base = str(root)
    entries = []
    for directory, names, files in os.walk(base):
        names.sort()
        for name in sorted(files):
            path = os.path.join(directory, name)
            entries.append((os.path.relpath(path, base).replace(os.sep, "/"), file_digest(path)))
    digest = hashlib.sha256()
    for relative, file_sha256 in sorted(entries):
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_sha256.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def raw_identity(raw_path, media_root) -> dict:
    """The identity of one RAW episode from what is on disk now. The metadata digest is None when the
    media directory has no ``metadata.json``."""
    raw_path, media_root = Path(raw_path), Path(media_root)
    metadata = media_root / RAW_MEDIA_METADATA
    return {
        "version": RAW_IDENTITY_VERSION,
        RAW_ARRAYS: file_digest(raw_path),
        RAW_MEDIA: tree_digest(media_root),
        RAW_METADATA: file_digest(metadata) if metadata.is_file() else None,
    }


# Where a recorder that takes the identity itself keeps it: beside the episode, never inside its media,
# which the identity covers.
RAW_IDENTITY_SIDECAR = "_identity.json"


def recording_identity_path(raw_path) -> Path:
    raw_path = Path(raw_path)
    return raw_path.with_name(f"{raw_path.stem}{RAW_IDENTITY_SIDECAR}")


def read_recording_identity(raw_path) -> dict | None:
    """The identity a recorder took of ``raw_path`` when the recording completed, or None when it took none."""
    path = recording_identity_path(raw_path)
    if not path.is_file():
        return None
    recorded = json.loads(path.read_text())
    return recorded if isinstance(recorded, dict) and is_sha256(recorded.get(RAW_ARRAYS)) else None


def identity_problems(recorded, found) -> list[str]:
    """Whether a RAW episode is still the one a recorded identity was taken of. Only what both state is
    compared: a field the record left out is not judged."""
    if not isinstance(recorded, dict) or not isinstance(found, dict):
        return ["raw identity: must be a record"]
    problems = []
    for field in (RAW_ARRAYS, RAW_MEDIA, RAW_METADATA):
        before, now = recorded.get(field), found.get(field)
        if before is None or now is None:
            continue
        if before != now:
            what, verb = {
                "raw_sha256": ("arrays", "differ"),
                "media_sha256": ("media", "differ"),
                "metadata_sha256": ("metadata", "differs"),
            }[field]
            problems.append(
                f"raw_identity.{field}: the RAW episode's {what} {verb} from what the identity was taken of"
            )
    return problems


def same_identity(recorded, found) -> bool:
    return identity_problems(recorded, found) == []
