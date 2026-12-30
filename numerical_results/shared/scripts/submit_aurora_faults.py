from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


REPO = Path(__file__).resolve().parents[3]
JOB = REPO / "numerical_results/shared/jobs/aurora_benchmark.pbs"
SCENARIOS = (
    ("reference", {}),
    ("adios-a1", {"MATTERGEN_FAULT_SCENARIO": "adios_read", "MATTERGEN_FAULT_FAILURES": "1"}),
    ("adios-a2", {"MATTERGEN_FAULT_SCENARIO": "adios_read", "MATTERGEN_FAULT_FAILURES": "2"}),
    ("adios-persistent", {"MATTERGEN_FAULT_SCENARIO": "adios_read", "MATTERGEN_FAULT_FAILURES": "6"}),
    ("gradient-nan", {"MATTERGEN_FAULT_SCENARIO": "gradient_nan"}),
    ("model-inconsistency", {"MATTERGEN_FAULT_SCENARIO": "model_inconsistency"}),
    ("straggler-010", {"MATTERGEN_FAULT_SCENARIO": "straggler", "MATTERGEN_FAULT_DELAY_SECONDS": "0.10"}),
    ("straggler-050", {"MATTERGEN_FAULT_SCENARIO": "straggler", "MATTERGEN_FAULT_DELAY_SECONDS": "0.50"}),
    ("straggler-100", {"MATTERGEN_FAULT_SCENARIO": "straggler", "MATTERGEN_FAULT_DELAY_SECONDS": "1.00"}),
)


def plan(nodes: int, repetitions: int) -> list[dict]:
    rows = []
    for name, fault in SCENARIOS:
        for trial in range(1, repetitions + 1):
            rows.append(
                {
                    "experiment": "S3",
                    "scenario": name,
                    "nodes": nodes,
                    "trial": trial,
                    "seed": 20261300 + trial,
                    "local_batch": 8,
                    "warmup_steps": 2,
                    "measured_steps": 8,
                    "fault": fault,
                }
            )
    return rows


def command(row: dict) -> list[str]:
    log_dir = REPO / "numerical_results/S3/aurora/logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    env = [
        f"REPO_ROOT={REPO}", "EXPERIMENT=S3", f"TRIAL={row['trial']}",
        f"LOCAL_BATCH={row['local_batch']}", "LOSS_REDUCE=sum",
        f"WARMUP_STEPS={row['warmup_steps']}", f"MEASURED_STEPS={row['measured_steps']}",
        f"SEED={row['seed']}",
        "MATTERGEN_FAULT_STEP=4", f"MATTERGEN_FAULT_RANK={12 if row['nodes'] > 1 else 1}",
        "MATTERGEN_ADIOS_READ_RETRIES=5", "MATTERGEN_ADIOS_READ_RETRY_DELAY=0.0",
        "NUM_WORKERS=0" if row["fault"].get("MATTERGEN_FAULT_SCENARIO") == "adios_read" else "NUM_WORKERS=8",
        "TIMING_EVERY=1",
    ]
    env += [f"{key}={value}" for key, value in row["fault"].items()]
    return [
        "qsub", "-N", f"cfg-s3-{row['scenario']}-{row['nodes']}n-t{row['trial']}",
        "-q", "debug" if row["nodes"] == 1 else "capacity",
        "-l", f"select={row['nodes']}", "-l", "walltime=00:45:00",
        "-o", str(log_dir), "-v", ",".join(env), str(JOB),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", type=int, choices=(1, 2), default=1)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--scenarios", default="")
    parser.add_argument("--max-submit", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    rows = plan(args.nodes, args.repetitions)
    if args.scenarios:
        selected = set(args.scenarios.split(","))
        rows = [row for row in rows if row["scenario"] in selected]
    path = REPO / "numerical_results/S3/manifests"
    path.mkdir(parents=True, exist_ok=True)
    (path / f"aurora_{args.nodes}node_plan.json").write_text(json.dumps(rows, indent=2) + "\n")
    if args.dry_run:
        print(json.dumps(rows, indent=2))
        return
    submitted_path = path / f"aurora_{args.nodes}node_submitted.json"
    submitted = json.loads(submitted_path.read_text()) if submitted_path.exists() else []
    already = {(row["scenario"], int(row["trial"])) for row in submitted}
    count = 0
    for row in rows:
        key = (row["scenario"], int(row["trial"]))
        if key in already or count >= args.max_submit:
            continue
        submitted.append({**row, "job_id": subprocess.check_output(command(row), text=True).strip()})
        already.add(key)
        count += 1
    submitted_path.write_text(json.dumps(submitted, indent=2) + "\n")
    for row in submitted[-count:] if count else []:
        print(row["scenario"], row["trial"], row["job_id"])
    print(f"submitted_now={count}")


if __name__ == "__main__":
    main()
