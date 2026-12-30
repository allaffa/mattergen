from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


REPO = Path(__file__).resolve().parents[3]
JOB = REPO / "numerical_results/shared/jobs/aurora_benchmark.pbs"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-submit", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    plan = []
    for trial, nodes in enumerate((1, 16), start=90):
        plan.append({
            "experiment": "S1", "nodes": nodes, "trial": trial, "local_batch": 32,
            "warmup_steps": 5, "measured_steps": 20, "seed": 20261350,
            "loss_reduce": "sum", "profile_data": 1,
            "queue": "capacity", "walltime": "01:00:00",
        })
    manifest_dir = REPO / "numerical_results/S1/manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    (manifest_dir / "aurora_profiling_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    state_path = manifest_dir / "aurora_profiling_submitted.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else []
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    already = {row["nodes"] for row in state}
    submitted = []
    for row in plan:
        if row["nodes"] in already or len(submitted) >= args.max_submit:
            continue
        log_dir = REPO / "numerical_results/S1/aurora/logs"
        env = ",".join([
            f"REPO_ROOT={REPO}", "EXPERIMENT=S1", f"TRIAL={row['trial']}",
            f"LOCAL_BATCH={row['local_batch']}", f"LOSS_REDUCE={row['loss_reduce']}",
            f"WARMUP_STEPS={row['warmup_steps']}", f"MEASURED_STEPS={row['measured_steps']}",
            f"SEED={row['seed']}", "TIMING_EVERY=1", "MATTERGEN_PROFILE_DATA=1",
        ])
        job = subprocess.check_output([
            "qsub", "-N", f"cfg-prof-{row['nodes']}n", "-q", "capacity",
            "-l", f"select={row['nodes']}", "-l", f"walltime={row['walltime']}",
            "-o", str(log_dir), "-v", env, str(JOB),
        ], text=True).strip()
        submitted.append({**row, "job_id": job})
    state += submitted
    state_path.write_text(json.dumps(state, indent=2) + "\n")
    print(json.dumps(submitted, indent=2))


if __name__ == "__main__":
    main()
