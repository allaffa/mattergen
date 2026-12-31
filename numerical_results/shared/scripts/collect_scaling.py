from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

from scaling_metrics import aggregate_trials, strong_scaling, trial_summary, weak_scaling


def walltime_seconds(value: str) -> float:
    if not value:
        return float("nan")
    parts = [int(part) for part in value.split(":")]
    if len(parts) == 3:
        return 3600 * parts[0] + 60 * parts[1] + parts[2]
    return float("nan")


def find_trials(root: Path) -> list[tuple[Path, dict]]:
    found = []
    for manifest_path in root.glob("**/job_manifest.json"):
        if "diagnostics" in manifest_path.parts:
            continue
        manifest = json.loads(manifest_path.read_text())
        found.append((manifest_path.parent, manifest))
    return sorted(found, key=lambda item: (item[1]["platform"], item[1]["nodes"], item[1]["trial"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("numerical_results"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-measured-steps", type=int, default=100)
    parser.add_argument("--allow-missing-fingerprint", action="store_true")
    parser.add_argument("--gradient-sync", choices=("ddp", "post_backward"), default="ddp")
    args = parser.parse_args()
    rows = []
    grouped = defaultdict(list)
    for trial_dir, manifest in find_trials(args.root):
        if manifest.get("gradient_sync", "ddp") != args.gradient_sync:
            continue
        if int(manifest.get("measured_steps", 0)) < args.min_measured_steps:
            continue
        if not args.allow_missing_fingerprint and not (trial_dir / "source_fingerprint.json").exists():
            continue
        telemetry = trial_dir / "telemetry"
        if not telemetry.exists():
            continue
        try:
            summary = trial_summary(telemetry)
        except ValueError:
            continue
        if int(summary["measured_steps"]) < args.min_measured_steps:
            continue
        topology = {
            "aurora": (6, 12), "frontier": (4, 8), "perlmutter": (4, 4),
        }[manifest["platform"]]
        manifest.setdefault("physical_accelerator_packages", int(manifest["nodes"]) * topology[0])
        manifest.setdefault("logical_accelerator_devices", int(manifest["nodes"]) * topology[1])
        scheduler_path = trial_dir / "scheduler_result.json"
        scheduler = json.loads(scheduler_path.read_text()) if scheduler_path.exists() else {}
        allocated_wall = walltime_seconds(scheduler.get("resources_used.walltime", ""))
        row = {
            **manifest,
            **{key: value for key, value in summary.items() if key != "steps"},
            "trial_dir": str(trial_dir),
            "allocated_wall_seconds": allocated_wall,
            "allocated_node_hours": int(manifest["nodes"]) * allocated_wall / 3600,
            "allocated_device_hours": int(manifest["ranks"]) * allocated_wall / 3600,
        }
        rows.append(row)
        grouped[(manifest["experiment"], manifest["platform"], int(manifest["nodes"]))].append(row)

    point_rows = []
    for (experiment, platform, nodes), trials in sorted(grouped.items()):
        point = aggregate_trials(trials)
        point.update({"experiment": experiment, "platform": platform, "nodes": nodes})
        point["ranks"] = int(trials[0]["ranks"])
        point["node_hours"] = nodes * float(point["elapsed_seconds"]) / 3600.0
        point["device_hours"] = (int(trials[0].get("ranks", 0))) * float(point["elapsed_seconds"]) / 3600.0
        point_rows.append(point)

    if not rows:
        raise RuntimeError(f"no completed benchmark trials below {args.root}")
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_json(args.out / "trials.json", orient="records", indent=2)
    points = pd.DataFrame(point_rows)
    points.to_csv(args.out / "scaling_points.csv", index=False)

    enriched = []
    for (experiment, platform), group in points.groupby(["experiment", "platform"]):
        records = group.to_dict(orient="records")
        baseline = min(int(row["ranks"]) for row in records)
        if experiment == "S1":
            records = weak_scaling(records, baseline)
        elif experiment == "S2":
            records = strong_scaling(records, baseline)
        for record in records:
            enriched.append(record)
    pd.DataFrame(enriched).to_csv(args.out / "scaling_metrics.csv", index=False)
    (args.out / "summary.json").write_text(
        json.dumps(
            {
                "completed_trials": len(rows),
                "scaling_points": len(point_rows),
                "platforms": sorted({row["platform"] for row in rows}),
                "experiments": sorted({row["experiment"] for row in rows}),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
