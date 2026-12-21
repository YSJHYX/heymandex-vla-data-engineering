"""The identity of a RAW episode as the pipeline carries it (the digests are in ``source_contract``).

A RAW episode's identity is taken once and then carried, never retaken: when the recording completes, when
the recorder does so, else by the first reader of the RAW, the curator, who keeps it in the cleaning report.
A later step that still finds the RAW compares what is there with the record; a difference is a refusal.
Nothing here recomputes an identity in place of a record, so that a changed RAW never becomes a new identity
that passes as the old one.

What the identity covers, and where each part is checked:

* the RAW arrays (``episode_XXXXXX.npz``): compared again by the export of every episode, and by the merge;
* the RAW media and the metadata beside it (``episode_XXXXXX_media/``): recorded by the curator, compared
  again by the export and the merge of a takeover; for a demonstration the record is carried and not read
  again, because a demonstration's media is large and the comparison would be paid three times per export;
* the curated episode (its metadata, its trajectory, its cleaning report): bound to the published row by
  their digests;
* the published episode (its stored vectors and its videos): bound to its provenance row by a content digest
  (``content_sha256``), which the publisher and the merge read back.

A RAW that has been archived elsewhere is not judged: its recorded identity is what the row states.
"""

from __future__ import annotations

import json
from pathlib import Path

from vla_data.contracts import source_contract as contract


def raw_media_root(raw_path: str | Path) -> Path:
    """The media directory beside a RAW episode: the AVP layout, ``episode_XXXXXX_media/``."""
    raw_path = Path(raw_path)
    return raw_path.with_name(f"{raw_path.stem}_media")


def recorded_identity(curated_dir: str | Path) -> dict | None:
    """The identity a curated episode's cleaning recorded of its RAW episode, or None when it recorded none."""
    report_path = Path(curated_dir) / "cleaning_report.json"
    if not report_path.is_file():
        return None
    recorded = json.loads(report_path.read_text()).get("raw_identity")
    if not isinstance(recorded, dict) or not contract.is_sha256(recorded.get(contract.RAW_ARRAYS)):
        return None
    return recorded


def identity_on_disk(raw_path: str | Path, *, media: bool = True) -> dict:
    """What is on disk now of a RAW episode. A part that is not there is None, and is then not judged."""
    raw_path = Path(raw_path)
    media_root = raw_media_root(raw_path)
    metadata = media_root / contract.RAW_MEDIA_METADATA
    return {
        contract.RAW_ARRAYS: contract.file_digest(raw_path) if raw_path.is_file() else None,
        contract.RAW_MEDIA: contract.tree_digest(media_root) if media and media_root.is_dir() else None,
        contract.RAW_METADATA: contract.file_digest(metadata) if media and metadata.is_file() else None,
    }


def identity_problems(curated_dir: str | Path, *, media: bool = True) -> list[str]:
    """Whether the RAW episode a curated episode was cleaned from is still the one its identity was taken of.

    Only what is still on disk is compared. A cleaning that recorded no identity is named as such.
    """
    curated_dir = Path(curated_dir)
    recorded = recorded_identity(curated_dir)
    if recorded is None:
        return ["raw_identity: the cleaning recorded no identity of its RAW episode"]
    metadata_path = curated_dir / "metadata.json"
    raw_path = json.loads(metadata_path.read_text()).get("source_episode_path") if metadata_path.is_file() else None
    if not isinstance(raw_path, str) or not raw_path:
        return ["source_episode_path: the curated episode does not say which RAW episode it was cleaned from"]
    return contract.identity_problems(recorded, identity_on_disk(raw_path, media=media))


def row_identity(recorded: dict | None, *, stage: str, established_by: str) -> dict:
    """What a provenance row keeps of a RAW identity beside the arrays' digest, which is ``source_raw_sha256``."""
    if not isinstance(recorded, dict):
        return {}
    return {
        "raw_identity": {
            "media_sha256": recorded.get(contract.RAW_MEDIA),
            "metadata_sha256": recorded.get(contract.RAW_METADATA),
            "stage": stage,
            "established_by": established_by,
        }
    }
