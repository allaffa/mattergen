from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def analyze_trial(directory: Path) -> dict:
    manifest = json.loads((directory / "job_manifest.json").read_text())
    scenario = manifest.get("fault_scenario", "") or "reference"
    scenario_key = scenario
    if scenario == "adios_read":
        scenario_key = f"adios_read_{manifest.get('fault_failures', 'unknown')}_failures"
    elif scenario == "straggler":
        scenario_key = f"straggler_{manifest.get('fault_delay_seconds', 'unknown')}s"
    fault_files = list((directory / "telemetry").glob("fault-rank-*.jsonl"))
    faults = [record for path in fault_files for record in jsonl(path)]
    rank_files = sorted((directory / "telemetry").glob("rank-*.jsonl"))
    ranks = []
    steps_by_rank = {}
    finished = 0
    for path in rank_files:
        records = jsonl(path)
        init = next(record for record in records if record.get("event") == "rank_initialized")
        rank = int(init["rank"])
        ranks.append(rank)
        rank_steps = [record for record in records if record.get("event") == "optimizer_step"]
        steps_by_rank[rank] = rank_steps
        finished += int(records[-1].get("event") == "rank_finished")
    target_rank = int(manifest.get("fault_rank") or 1)
    injected = [record for record in faults if record.get("action") != "training_interrupted"]
    detected = bool(injected)
    localized = int(any(record.get("rank") == target_rank for record in injected))
    recovery = False
    recovery_latency = np.nan
    scheduler_path = directory / "scheduler_result.json"
    scheduler = json.loads(scheduler_path.read_text()) if scheduler_path.exists() else {}
    scheduler_exit = scheduler.get("Exit_status")
    coherent_termination = bool(finished == len(ranks) == manifest["ranks"])
    expected_failure = scenario in {"gradient_nan"} or str(manifest.get("fault_failures", "")) == "6"
    if expected_failure and scheduler_exit is not None:
        coherent_termination = scheduler.get("job_state") == "F" and str(scheduler_exit) != "0"
    false_positive = scenario == "reference" and bool(faults)
    detail = {}

    if scenario == "adios_read":
        first = min((record["time_ns"] for record in faults if record["action"] == "adios_read_injected"), default=None)
        recovered = [record for record in faults if record["action"] == "adios_read_recovered"]
        recovery = bool(recovered) and coherent_termination
        recovery_latency = (recovered[0]["time_ns"] - first) / 1.0e9 if first and recovered else np.nan
        detected = first is not None
        localized = int(any(record.get("rank") == target_rank and record["action"] == "adios_read_injected" for record in faults))
        detail = {"injected_failures": sum(record["action"] == "adios_read_injected" for record in faults)}
    elif scenario == "gradient_nan":
        detected = any(record.get("action") == "nonfinite_gradient_detected" for record in faults)
        localized = int(any(record.get("action") == "gradient_nan_injected" and record.get("rank") == target_rank for record in faults))
        coherent_termination = detected and finished == 0
    elif scenario == "model_inconsistency":
        checksum_ranges = []
        common = sorted(set.intersection(*(set(row["global_step"] for row in rows) for rows in steps_by_rank.values())))
        for step in common:
            checksums = [next(row for row in steps_by_rank[rank] if row["global_step"] == step).get("parameter_checksum")
                         for rank in sorted(steps_by_rank)]
            checksums = [value for value in checksums if value is not None]
            if checksums:
                checksum_ranges.append(max(checksums) - min(checksums))
        detected = bool(checksum_ranges) and max(checksum_ranges) > 1.0e-12
        localized = int(any(record.get("action") == "parameter_perturbed" and record.get("rank") == target_rank for record in faults))
        detail = {"max_checksum_spread": max(checksum_ranges) if checksum_ranges else np.nan}
    elif scenario == "straggler":
        target_step = int(manifest["fault_step"]) + 1
        by_step = []
        for rank, rows in steps_by_rank.items():
            row = next((row for row in rows if int(row["global_step"]) == target_step), None)
            if row is not None:
                by_step.append((rank, row.get("data_seconds", row["elapsed_seconds"])))
        target_time = next((elapsed for rank, elapsed in by_step if rank == target_rank), np.nan)
        other = [elapsed for rank, elapsed in by_step if rank != target_rank]
        median_other = float(np.median(other)) if other else np.nan
        detected = bool(np.isfinite(target_time)) and target_time > median_other
        localized = int(detected)
        detail = {"target_elapsed_seconds": target_time, "median_other_elapsed_seconds": median_other,
                  "additional_runtime": target_time - median_other}

    return {
        "job_dir": str(directory), "platform": manifest["platform"], "scenario": scenario_key,
        "nodes": manifest["nodes"], "trial": manifest["trial"], "ranks": manifest["ranks"],
        "detected": int(detected), "localized": localized, "automatic_recovery": int(recovery),
        "coherent_termination": int(coherent_termination), "expected_failure": int(expected_failure),
        "false_positive": int(false_positive), "finished_ranks": finished,
        "recovery_latency_seconds": recovery_latency,
        "pbs_exit_status": scheduler_exit,
        **detail,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("numerical_results/S3"))
    parser.add_argument("--out", type=Path, default=Path("numerical_results/S3/metrics"))
    args = parser.parse_args()
    rows = []
    for manifest in args.root.glob("**/job_manifest.json"):
        directory = manifest.parent
        if list((directory / "telemetry").glob("rank-*.jsonl")):
            rows.append(analyze_trial(directory))
    if not rows:
        raise RuntimeError(f"no completed S3 trials below {args.root}")
    data = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.out / "fault_trials.csv", index=False)
    summary = data.groupby(["platform", "scenario"]).agg(
        repetitions=("trial", "count"),
        detection_rate=("detected", "mean"),
        localization_accuracy=("localized", "mean"),
        recovery_success_rate=("automatic_recovery", "mean"),
        coherent_termination=("coherent_termination", "mean"),
        false_positive_rate=("false_positive", "mean"),
        recovery_latency_seconds=("recovery_latency_seconds", "median"),
    ).reset_index()
    summary.to_csv(args.out / "fault_summary.csv", index=False)
    summary.to_latex(args.out / "fault_summary.tex", index=False, escape=True, float_format="%.3f")


if __name__ == "__main__":
    main()
