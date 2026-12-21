"""Atomic local-only LeRobot export over direct D2+D3 or optional manifest runs."""

import json
import tempfile
import time
from collections.abc import Collection
from pathlib import Path

from vla_data.batch.runner import _publish_directory
from vla_data.export.json_frames import export_frame_json
from vla_data.export.plan import make_mainline_plan, make_plan, plan_summary
from vla_data.export.runtime import worker_call
from vla_data.export.validator import validate_lerobot_export
from vla_data.manifest import SplitConfig



def _record_content(root: Path, evidence: dict) -> None:
    """Write each episode's content digests, as the validation read them, into its provenance rows."""
    digests = {
        run["export_run_id"]: run["content_sha256"]
        for run in evidence.get("runs", [])
        if run.get("content_sha256") is not None
    }
    if not digests:
        return
    paths = [root / "export_provenance.jsonl", *(root / split / "meta/source_provenance.jsonl" for split in ("train", "val"))]
    for path in paths:
        if not path.is_file():
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        path.write_text(
            "".join(
                json.dumps(
                    {**row, "content_sha256": digests[row["export_run_id"]]}
                    if row.get("export_run_id") in digests
                    else row,
                    sort_keys=True,
                    ensure_ascii=False,
                )
                + "\n"
                for row in rows
            )
        )


def export_lerobot(
    manifest_root: str | Path | None,
    output_root: str | Path,
    *,
    curated_root: str | Path | None = None,
    quality_root: str | Path | None = None,
    episode: str | None = None,
    validation_fraction: float = 0.0,
    split_seed: int = 0,
    dataset_name: str = "vla-local",
    lerobot_python: str | Path | None = None,
    frame_json_root: str | Path | None = None,
    force: bool = False,
    dry_run: bool = False,
    dagger: bool = False,
    confirmed_finish: Collection[str] = (),
) -> dict:
    """Build one LeRobot dataset. ``dagger`` exports a real-robot DAgger batch: hand-only
    takeovers with their expert masks stored per frame, to a repository of their own.
    ``confirmed_finish`` names the takeovers of that batch whose end the operator who watched them
    confirmed by hand (the user's decision of 2026-12-21): one that ended on the session's
    confirmation and the backend's acknowledgement is exported for them, and its rows say so."""

    started = time.monotonic()
    direct = curated_root is not None or quality_root is not None
    if manifest_root is not None and direct:
        raise ValueError(
            "choose direct --curated-root/--quality-root or --manifest-root"
        )
    if dagger and not direct:
        raise ValueError("a DAgger export needs curated_root and quality_root")
    if confirmed_finish and not dagger:
        raise ValueError("confirming a takeover's end by hand is for a DAgger export")
    confirmed_finish = tuple(sorted(set(confirmed_finish)))
    if manifest_root is None and not (
        curated_root is not None and quality_root is not None
    ):
        raise ValueError("direct export requires both curated_root and quality_root")
    split_config = SplitConfig(
        validation_fraction=validation_fraction,
        seed=split_seed,
    )
    plan = (
        make_mainline_plan(
            curated_root,
            quality_root,
            dataset_name,
            split_config=split_config,
            episode=episode,
            dagger=dagger,
            confirmed_finish=confirmed_finish,
        )
        if direct
        else make_plan(manifest_root, dataset_name)
    )
    if dagger and not plan["runs"]:
        raise ValueError(
            "DAgger export has no eligible hand-only takeover run: "
            + "; ".join(
                f"{source['episode_id']}: {', '.join(source['reasons']) or 'not eligible'}"
                for source in plan["sources"]
            )
        )
    output = Path(output_root).absolute()
    if output.is_symlink():
        raise ValueError("export output must not be a symlink")
    output = output.resolve()
    inputs = [Path(p).resolve() for p in plan["input_roots"].values()]
    if manifest_root is not None:
        inputs.append(Path(manifest_root).resolve())
    if any(output == p or output in p.parents or p in output.parents for p in inputs):
        raise ValueError("export output must be separate from every input tree")
    if frame_json_root is not None:
        json_output = Path(frame_json_root).absolute()
        if json_output.is_symlink() or json_output.exists():
            raise ValueError("frame JSON output must be a new directory")
        json_output = json_output.resolve()
        if any(
            json_output == p or json_output in p.parents or p in json_output.parents
            for p in [output, *inputs]
        ):
            raise ValueError(
                "frame JSON output must be separate from inputs and LeRobot output"
            )

    def finish(result):
        if frame_json_root is not None:
            result["frame_json"] = export_frame_json(
                output, frame_json_root, lerobot_python=lerobot_python
            )
            result["wall_time_s"] = time.monotonic() - started
        return result

    summary = {
        **plan_summary(plan),
        "schema_name": "vla_lerobot_export",
        "schema_version": 1,
        "source_mode": plan.get("source_mode", "OPTIONAL_SEMANTIC_MANIFEST"),
        "input_roots": plan["input_roots"],
        "episode": plan.get("episode"),
        "split_config": plan.get("split_config"),
        "manifest_root": plan.get("manifest_root"),
        "dataset_name": dataset_name,
        "camera_transforms": plan["camera_transforms"],
    }
    if dagger and confirmed_finish:
        # What the independent validation rebuilds the plan from: the takeovers the operator confirmed.
        summary["confirmed_finish"] = list(confirmed_finish)
    if dry_run:
        return {**summary, "status": "DRY_RUN"}
    runtime = worker_call("probe", {}, lerobot_python)
    if output.exists():
        if not (output / "export_summary.json").is_file():
            raise ValueError("refusing to replace unmanaged output directory")
        if not force:
            valid = validate_lerobot_export(
                output, lerobot_python=lerobot_python, manifest_root=manifest_root
            )
            if (
                valid.passed
                and json.loads((output / "export_summary.json").read_text())[
                    "fingerprint"
                ]
                == plan["fingerprint"]
                and json.loads((output / "export_summary.json").read_text())["runtime"]
                == runtime
            ):
                return finish(
                    {
                        **summary,
                        "status": "SKIPPED",
                        "wall_time_s": time.monotonic() - started,
                    }
                )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{output.name}.staging-", dir=output.parent
    ) as temporary:
        staging = Path(temporary) / "dataset"
        staging.mkdir()
        worker_call(
            "write", {"plan": plan, "output_root": str(staging)}, lerobot_python
        )
        summary["runtime"] = runtime
        (staging / "export_summary.json").write_text(
            json.dumps(summary, sort_keys=True, indent=2) + "\n"
        )
        (staging / "export_provenance.jsonl").write_text(
            "".join(
                json.dumps(
                    {k: v for k, v in run.items() if k != "images"},
                    sort_keys=True,
                    ensure_ascii=False,
                )
                + "\n"
                for run in plan["runs"]
            )
        )
        for split in ("train", "val"):
            split_runs = [run for run in plan["runs"] if run["split"] == split]
            if not split_runs:
                continue
            (staging / split / "meta" / "source_provenance.jsonl").write_text(
                "".join(
                    json.dumps(
                        {key: value for key, value in run.items() if key != "images"},
                        sort_keys=True,
                        ensure_ascii=False,
                    )
                    + "\n"
                    for run in split_runs
                )
            )
        valid = validate_lerobot_export(
            staging, lerobot_python=lerobot_python, manifest_root=manifest_root
        )
        if not valid.passed:
            raise ValueError(f"independent export validation failed: {valid.errors}")
        # What was written of each episode, as the validation just read it from the files, is kept with the
        # episode's source record: a reader that finds something else there knows it was changed since.
        _record_content(staging, valid.evidence)
        current = (
            make_mainline_plan(
                curated_root,
                quality_root,
                dataset_name,
                split_config=split_config,
                episode=episode,
                dagger=dagger,
                confirmed_finish=confirmed_finish,
            )
            if direct
            else make_plan(manifest_root, dataset_name)
        )
        if current["fingerprint"] != plan["fingerprint"]:
            raise ValueError("source changed during export")
        (staging / "export_validation.json").write_text(
            json.dumps(valid.evidence, sort_keys=True, indent=2) + "\n"
        )
        _publish_directory(staging, output)
    return finish(
        {**summary, "status": "BUILT", "wall_time_s": time.monotonic() - started}
    )
