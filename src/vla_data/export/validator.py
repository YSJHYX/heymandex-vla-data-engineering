"""Independent source-plan reconstruction and official on-disk LeRobot reload."""

import json
from dataclasses import dataclass
from pathlib import Path

from vla_data.export.plan import make_mainline_plan, make_plan
from vla_data.export.runtime import worker_call
from vla_data.manifest import SplitConfig


@dataclass(frozen=True)
class ExportValidation:
    errors: tuple[str, ...]
    evidence: dict

    @property
    def passed(self) -> bool:
        return not self.errors


def validate_lerobot_export(
    output_root: str | Path,
    *,
    lerobot_python: str | Path | None = None,
    manifest_root: str | Path | None = None,
) -> ExportValidation:
    try:
        root = Path(output_root).resolve()
        summary = json.loads((root / "export_summary.json").read_text())
        if (
            summary.get("schema_name") != "vla_lerobot_export"
            or summary.get("schema_version") != 1
        ):
            raise ValueError("unsupported export summary schema")
        if summary.get("runtime", {}).get("codebase_version") != "v2.1":
            raise ValueError("missing or unsupported writer runtime identity")
        if summary.get("source_mode") == "DIRECT_D2_D3":
            split = summary["split_config"]
            plan = make_mainline_plan(
                summary["input_roots"]["curated"],
                summary["input_roots"]["quality"],
                summary["dataset_name"],
                split_config=SplitConfig(
                    validation_fraction=split["validation_fraction"],
                    seed=split["seed"],
                ),
                episode=summary.get("episode"),
                dagger=summary.get("kind") == "dagger",
                confirmed_finish=summary.get("confirmed_finish") or (),
            )
        else:
            plan = make_plan(
                manifest_root or summary["manifest_root"], summary["dataset_name"]
            )
        if summary["fingerprint"] != plan["fingerprint"]:
            raise ValueError("export fingerprint is stale")
        provenance = [
            json.loads(line)
            for line in (root / "export_provenance.jsonl").read_text().splitlines()
        ]
        expected = [{k: v for k, v in r.items() if k != "images"} for r in plan["runs"]]

        # The content digests the runner recorded after the export are not the plan's; they are checked
        # below against the files.
        def source_only(row):
            return {k: v for k, v in row.items() if k != "images" and k != "content_sha256"}

        if [source_only(row) for row in provenance] != expected:
            raise ValueError("export provenance differs from contiguous source runs")
        for split in ("train", "val"):
            split_expected = [row for row in expected if row["split"] == split]
            split_path = root / split / "meta" / "source_provenance.jsonl"
            if not split_expected:
                if split_path.exists():
                    raise ValueError(
                        "empty split unexpectedly contains source provenance"
                    )
                continue
            split_provenance = [
                json.loads(line)
                for line in split_path.read_text().splitlines()
                if line.strip()
            ]
            if [source_only(row) for row in split_provenance] != split_expected:
                raise ValueError(f"{split} Hub provenance differs from source plan")
        train = {r["source_episode_id"] for r in provenance if r["split"] == "train"}
        val = {r["source_episode_id"] for r in provenance if r["split"] == "val"}
        if train & val:
            raise ValueError("source train/val overlap")
        evidence = worker_call(
            "validate", {"plan": plan, "output_root": str(root)}, lerobot_python
        )
        # A recorded content digest is the digest of the files as they are, which the validation has just read.
        recorded = {row.get("export_run_id"): row.get("content_sha256") for row in provenance}
        for run in evidence.get("runs", []):
            stated = recorded.get(run.get("export_run_id"))
            if stated is not None and run.get("content_sha256") is not None and stated != run["content_sha256"]:
                raise ValueError(
                    f"recorded content digest differs from the files: {run.get('export_run_id')}"
                )
        return ExportValidation((), evidence)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return ExportValidation((str(exc),), {})
