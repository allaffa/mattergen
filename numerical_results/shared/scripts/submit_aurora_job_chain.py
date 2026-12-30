from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


REPO = Path(__file__).resolve().parents[3]
JOB = REPO / "numerical_results/shared/jobs/aurora_benchmark.pbs"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trial", type=int, default=1)
    parser.add_argument("--max-submit", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    base = REPO / f"numerical_results/S3/aurora/job-chain/trial-{args.trial}"
    pinned = REPO / "experiments/E1_chemical_fidelity/checkpoints/chemforcegen_corrected_v1/checkpoints/last.ckpt"
    rows = []
    previous_checkpoint = pinned
    manifest_dir = REPO / "numerical_results/S3/manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    state_path = manifest_dir / f"aurora_job_chain_trial_{args.trial}_submitted.json"
    jobs = json.loads(state_path.read_text()) if state_path.exists() else []
    dependency = jobs[-1] if jobs else None
    submitted_now = 0
    for index, stop_step in enumerate((25, 50, 75), start=1):
        out = base / f"allocation-{index}"
        variables = {
            "REPO_ROOT": str(REPO), "EXPERIMENT": "S3", "TRIAL": str(args.trial),
            "LOCAL_BATCH": "8", "LOSS_REDUCE": "sum", "NUM_WORKERS": "0",
            "CHECKPOINT_EVERY": "25", "SEED": str(20263000 + args.trial),
            "CHECKPOINT_PATH": str(previous_checkpoint),
            "CHECKPOINT_LOAD_MODE": "weights_only" if index == 1 else "resume",
            "WARMUP_STEPS": "0", "MEASURED_STEPS": str(stop_step), "OUT": str(out),
        }
        row = {"allocation": index, "stop_step": stop_step, "dependency": dependency, "variables": variables}
        rows.append(row)
        if not args.dry_run and len(jobs) < index and submitted_now < args.max_submit:
            command = [
                "qsub", "-N", f"cfg-s3f-{index}-t{args.trial}", "-q", "capacity",
                "-l", "select=1", "-l", "walltime=00:45:00",
                "-o", str(REPO / "numerical_results/S3/aurora/logs"),
                "-v", ",".join(f"{key}={value}" for key, value in variables.items()),
            ]
            if dependency:
                command += ["-W", f"depend=afterok:{dependency.split('.')[0]}"]
            command.append(str(JOB))
            dependency = subprocess.check_output(command, text=True).strip()
            jobs.append(dependency)
            submitted_now += 1
        previous_checkpoint = out / "raw/checkpoints/last.ckpt"
    manifest_dir = REPO / "numerical_results/S3/manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    (manifest_dir / f"aurora_job_chain_trial_{args.trial}.json").write_text(json.dumps(rows, indent=2) + "\n")
    if jobs:
        state_path.write_text(json.dumps(jobs, indent=2) + "\n")
    print(json.dumps(jobs if jobs else rows, indent=2))


if __name__ == "__main__":
    main()
