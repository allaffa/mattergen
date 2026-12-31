from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


REPO = Path(__file__).resolve().parents[3]
JOB = REPO / "numerical_results/shared/jobs/aurora_benchmark.pbs"


def queue_for_nodes(nodes: int) -> tuple[str, str]:
    if nodes <= 16:
        return "capacity", "01:00:00"
    if nodes <= 256:
        return "debug-scaling", "01:00:00"
    return "prod", "12:00:00"


def plan(experiment: str, max_nodes: int, repetitions: int, smoke: bool) -> list[dict]:
    if experiment == "S1":
        nodes = [n for n in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024) if n <= max_nodes]
        local_batch = lambda _n: 32
        loss_reduce = "sum"
    elif experiment == "S2":
        nodes = [n for n in (1, 2, 4, 8, 16, 32) if n <= max_nodes]
        local_batch = lambda n: 384 // (12 * n)
        loss_reduce = "per_atom_mean"
    else:
        raise ValueError("experiment must be S1 or S2")
    if smoke:
        nodes = [1, 2]
        repetitions = 1
        warmup, measured = 2, 3
    else:
        warmup, measured = 20, 100
    rows = []
    for n in nodes:
        queue, walltime = queue_for_nodes(n)
        batch = local_batch(n)
        if batch < 1:
            raise ValueError(f"{experiment} node count {n} gives an empty local batch")
        point_repetitions = repetitions if n <= 128 else 1
        for trial in range(1, point_repetitions + 1):
            rows.append(
                {
                    "experiment": experiment,
                    "nodes": n,
                    "trial": trial,
                    "seed": 20261229 + trial - 1,
                    "local_batch": batch,
                    "loss_reduce": loss_reduce,
                    "warmup_steps": warmup,
                    "measured_steps": measured,
                    "queue": queue,
                    "walltime": walltime,
                }
            )
    return rows


def command(row: dict) -> list[str]:
    log_dir = REPO / f"numerical_results/{row['experiment']}/aurora/logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    env = ",".join(
        [
            f"REPO_ROOT={REPO}",
            f"EXPERIMENT={row['experiment']}",
            f"TRIAL={row['trial']}",
            f"LOCAL_BATCH={row['local_batch']}",
            f"LOSS_REDUCE={row['loss_reduce']}",
            f"WARMUP_STEPS={row['warmup_steps']}",
            f"MEASURED_STEPS={row['measured_steps']}",
            f"SEED={row['seed']}",
            f"GRADIENT_SYNC={row.get('gradient_sync', 'ddp')}",
        ]
    )
    if row["experiment"] == "S2":
        env += ",MATTERGEN_DETERMINISTIC_CORRUPTION=1,MATTERGEN_CORRUPTION_SEED=20261229"
    return [
        "qsub",
        "-N", f"cfg-{row['experiment'].lower()}-{row['nodes']}n-t{row['trial']}",
        "-q", row["queue"],
        "-l", f"select={row['nodes']}",
        "-l", f"walltime={row['walltime']}",
        "-o", str(log_dir),
        "-v", env,
        str(JOB),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=("S1", "S2"))
    parser.add_argument("--max-nodes", type=int, required=True)
    parser.add_argument("--nodes", default="")
    parser.add_argument("--trials", default="")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-submit", type=int, default=5)
    parser.add_argument("--queue", default="")
    parser.add_argument("--force-resubmit", action="store_true")
    parser.add_argument("--gradient-sync", choices=("ddp", "post_backward"), default="ddp")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    rows = plan(args.experiment, args.max_nodes, args.repetitions, args.smoke)
    for row in rows:
        row["gradient_sync"] = args.gradient_sync
    if args.nodes:
        selected_nodes = {int(value) for value in args.nodes.split(",")}
        rows = [row for row in rows if row["nodes"] in selected_nodes]
    if args.trials:
        selected_trials = {int(value) for value in args.trials.split(",")}
        rows = [row for row in rows if row["trial"] in selected_trials]
    if args.queue:
        for row in rows:
            row["queue"] = args.queue
    manifest_dir = REPO / f"numerical_results/{args.experiment}/manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    campaign = "campaign" if args.gradient_sync == "ddp" else f"campaign_{args.gradient_sync}"
    manifest = manifest_dir / ("aurora_smoke_plan.json" if args.smoke else f"aurora_{campaign}_plan.json")
    manifest.write_text(json.dumps(rows, indent=2) + "\n")
    if args.dry_run:
        print(json.dumps(rows, indent=2))
        return
    submitted_path = manifest_dir / ("aurora_smoke_submitted.json" if args.smoke else f"aurora_{campaign}_submitted.json")
    submitted = json.loads(submitted_path.read_text()) if submitted_path.exists() else []
    already = set() if args.force_resubmit else {
        (int(row["nodes"]), int(row["trial"])) for row in submitted
    }
    count = 0
    errors = []
    submitted_now = []
    for row in rows:
        key = (row["nodes"], row["trial"])
        if key in already or count >= args.max_submit:
            continue
        try:
            job = subprocess.check_output(command(row), text=True, stderr=subprocess.STDOUT).strip()
        except subprocess.CalledProcessError as exc:
            errors.append({**row, "error": exc.output.strip()})
            break
        entry = {**row, "job_id": job}
        submitted.append(entry)
        submitted_now.append(entry)
        already.add(key)
        count += 1
    submitted_path.write_text(json.dumps(submitted, indent=2) + "\n")
    errors_path = manifest_dir / ("aurora_smoke_submit_errors.json" if args.smoke else f"aurora_{campaign}_submit_errors.json")
    errors_path.write_text(json.dumps(errors, indent=2) + "\n")
    for row in submitted_now:
        print(row["nodes"], row["trial"], row["job_id"])
    selected_keys = {(row["nodes"], row["trial"]) for row in rows}
    submitted_keys = {(int(row["nodes"]), int(row["trial"])) for row in submitted}
    print(
        f"submitted_now={count} already_submitted={len(selected_keys & submitted_keys)} "
        f"pending={len(selected_keys - submitted_keys)}"
    )


if __name__ == "__main__":
    main()
