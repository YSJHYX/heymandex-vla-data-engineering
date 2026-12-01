"""One explicit publication-only label correction; RAW identity stays immutable."""

from __future__ import annotations

import hashlib

RULE = "motor_placing_terminal_period_v1"
ORIGINAL = "Place the motor into the fixture"
PUBLISHED = ORIGINAL + "."


def task_hash(task: str) -> str:
    return hashlib.sha256(task.encode("utf-8")).hexdigest()


def published_task(task: str) -> str:
    # Do not trim, lowercase, or normalize any other instruction.
    return PUBLISHED if task == ORIGINAL else task


def published_provenance(row: dict, original_hash: str) -> dict:
    """Validate the exception and return its explicit, reproducible audit record.

    The known hash pair also admits the already-corrected HF baseline, which
    predates this record. Its immutable source_run_key is checked by the caller
    before the record is persisted in the next cumulative publication.
    """
    task = row["task_instruction"]
    current_hash = task_hash(task)
    if row["task_instruction_sha256"] != current_hash:
        raise ValueError("source task instruction hash mismatch")
    corrected = original_hash == task_hash(ORIGINAL) and task in (ORIGINAL, PUBLISHED)
    if original_hash != current_hash and not corrected:
        raise ValueError("exported task differs from original instruction")
    record = (
        {
            "rule": RULE,
            "original_instruction": ORIGINAL,
            "original_sha256": task_hash(ORIGINAL),
            "published_instruction": PUBLISHED,
            "published_sha256": task_hash(PUBLISHED),
        }
        if corrected
        else None
    )
    if "task_normalization" in row and row["task_normalization"] != record:
        raise ValueError("task normalization record differs from the allowed rule")
    result = dict(row)
    if record is not None:
        result.update(
            task_instruction=PUBLISHED,
            task_instruction_sha256=record["published_sha256"],
            task_normalization=record,
        )
    return result
