from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


REPO = Path(__file__).resolve().parents[3]
JOB = REPO / "numerical_results/shared/jobs/aurora_benchmark.pbs"


def qsub(name: str, out: Path, variables: dict[str, str], dependency: str | None = None) -> str:
    log_dir = REPO / "numerical_results/S3/aurora/logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "qsub", "-N", name, "-q", "capacity", "-l", "select=1", "-l", "walltime=01:00:00",
        "-o", str(log_dir), "-v", ",".join(f"{key}={value}" for key, value in variables.items()),
    ]
    if dependency:
        cmd.extend(["-W", f"depend=afterany:{dependency.split('.')[0]}"])
    cmd.append(str(JOB))
    return subprocess.check_output(cmd, text=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trial", type=int, default=1)
    parser.add_argument("--phase", choices=("initial", "restart"), default="initial")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    base = REPO / f"numerical_results/S3/aurora/checkpoint-recovery/trial-{args.trial}"
    common = {
        "REPO_ROOT": str(REPO), "EXPERIMENT": "S3", "TRIAL": str(args.trial),
        "LOCAL_BATCH": "8", "LOSS_REDUCE": "sum", "NUM_WORKERS": "0",
        "CHECKPOINT_EVERY": "50", "SEED": str(20262000 + args.trial),
        "CHECKPOINT_PATH": str(REPO / "experiments/E1_chemical_fidelity/checkpoints/chemforcegen_corrected_v1/checkpoints/last.ckpt"),
    }
    plan = {
        "reference": {
            **common, "OUT": str(base / "reference"), "CHECKPOINT_LOAD_MODE": "weights_only",
            "WARMUP_STEPS": "0", "MEASURED_STEPS": "100",
        },
        "interrupted": {
            **common, "OUT": str(base / "interrupted"), "CHECKPOINT_LOAD_MODE": "weights_only",
            "WARMUP_STEPS": "0", "MEASURED_STEPS": "65",
            "MATTERGEN_FAULT_SCENARIO": "training_interrupt", "MATTERGEN_FAULT_STEP": "65",
        },
        "restart": {
            **common, "OUT": str(base / "restart"), "CHECKPOINT_LOAD_MODE": "resume",
            "CHECKPOINT_PATH": str(base / "interrupted/raw/checkpoints/last.ckpt"),
            "WARMUP_STEPS": "0", "MEASURED_STEPS": "100",
        },
    }
    manifest_dir = REPO / "numerical_results/S3/manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    (manifest_dir / f"aurora_checkpoint_recovery_trial_{args.trial}.json").write_text(
        json.dumps(plan, indent=2) + "\n"
    )
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    submitted_path = manifest_dir / f"aurora_checkpoint_recovery_trial_{args.trial}_submitted.json"
    result = json.loads(submitted_path.read_text()) if submitted_path.exists() else {}
    if args.phase == "initial":
        if "reference" not in result:
            result["reference"] = qsub(f"cfg-s3e-ref-t{args.trial}", base / "reference", plan["reference"])
        if "interrupted" not in result:
            result["interrupted"] = qsub(f"cfg-s3e-int-t{args.trial}", base / "interrupted", plan["interrupted"])
    else:
        if "interrupted" not in result:
            raise RuntimeError("submit the initial phase first")
        if "restart" not in result or args.force:
            result["restart"] = qsub(
                f"cfg-s3e-res-t{args.trial}", base / "restart", plan["restart"], result["interrupted"]
            )
    submitted_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
