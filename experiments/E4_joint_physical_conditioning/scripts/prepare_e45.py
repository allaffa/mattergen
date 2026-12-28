#!/usr/bin/env python
"""Build C1/C4 manifests after generation and schedule C4 MLIP + E4/E5 reports."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
E1 = REPO / "experiments" / "E1_chemical_fidelity"
E4 = REPO / "experiments" / "E4_joint_physical_conditioning"
E5 = REPO / "experiments" / "E5_generative_quality"
E3_JOB = REPO / "experiments" / "E3_force_validation" / "jobs" / "e3_mlip_aurora.pbs"
sys.path.insert(0, str(E1 / "scripts"))
from e1lib.analysis import build_full_manifest  # noqa: E402
from run_generation import read_plan  # noqa: E402


def manifest(config_path: Path, plan_path: Path, results: Path, out: Path, expected: int) -> pd.DataFrame:
    config = json.loads(config_path.read_text())
    rows = [row for group in read_plan(plan_path).values() for row in group]
    table, audit = build_full_manifest(results, config, rows, list(config["campaigns"]))
    bad = {key: len(audit[key]) for key in ("missing", "duplicates", "unexpected")}
    if len(table) != expected or any(bad.values()):
        raise RuntimeError(f"incomplete {results}: rows={len(table)} audit={bad}")
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    return table


def active_jobs() -> dict[str, str]:
    text = subprocess.run(["qstat", "-u", os.environ["USER"]], text=True, capture_output=True).stdout
    jobs = {}
    for line in text.splitlines():
        columns = line.split()
        if len(columns) < 4 or not columns[0][0].isdigit():
            continue
        name = columns[3]
        if name in {"e4-c4-mace", "e4-c4-uma"}:
            jobs[name] = columns[0].split(".")[0]
    return jobs


def main() -> None:
    c1 = manifest(
        E1 / "configs" / "corrected_v1" / "plan_config_C1_restore.json",
        E1 / "configs" / "sample_plan_E1.csv",
        E1 / "results_c1_restore",
        E1 / "analysis_corrected_v1" / "sample_manifest_c1.csv",
        4000,
    )
    c4 = manifest(
        E4 / "configs" / "plan_config_E4V1.json",
        E4 / "configs" / "sample_plan_E4V1.csv",
        E4 / "generation",
        E4 / "manifests" / "sample_manifest.csv",
        2500,
    )
    mlip = E4 / "mlip_validation"
    MACE = "mace-mp-0-small:mace-mp-0-medium:mace-mp-0-large:mace-mp-0b-small:mace-mp-0b-medium:mace-mp-0b2-small:mace-mp-0b2-medium:mace-mp-0b2-large:mace-mp-0b3-medium:mace-mpa-0-medium:mace-omat-0-small:mace-omat-0-medium:mace-matpes-pbe-0:mace-matpes-r2scan-0:mace-mh-0-omat:mace-mh-1-omat"
    UMA = "uma-s-1p1-omat:uma-s-1p2-omat:uma-s-1p2p1-omat:uma-m-1p1-omat"
    env = f"REPO_ROOT={REPO},MANIFESTS={E4 / 'manifests' / 'sample_manifest.csv'},ROOTS={E4},OUT={mlip},MIN_VOLUME_PER_ATOM=0.5"
    existing = active_jobs()
    jobs = []
    for name, backend, models in (("e4-c4-mace", "mace", MACE), ("e4-c4-uma", "uma", UMA)):
        completed = len(list((mlip).glob(f"{backend}-*/*/*/*.csv")))
        if backend == "uma":
            completed = len(list(mlip.glob("uma-*/*/*/*.csv")))
        if completed == (320 if backend == "mace" else 80):
            continue
        if name in existing:
            jobs.append(existing[name])
            continue
        cmd = ["qsub", "-N", name, "-q", "debug", "-l", "select=1", "-l", "walltime=01:00:00",
               "-o", str(E4 / "logs"), "-v", env + f",BACKEND={backend},MODELS={models}",
               str(E3_JOB)]
        jobs.append(subprocess.check_output(cmd, text=True).strip())
    dependency = ":".join(job.split(".")[0] for job in jobs)
    if jobs:
        report = subprocess.check_output(
            ["qsub", "-N", "e4-e5-report", "-q", "capacity", "-l", "select=1",
             "-l", "walltime=04:00:00", "-W", f"depend=afterok:{dependency}",
             "-o", str(E4 / "logs"), "-v", f"REPO_ROOT={REPO}",
             str(E4 / "jobs" / "e4_e5_postprocess.pbs")],
            text=True,
        ).strip()
        e5 = subprocess.check_output(
            ["qsub", "-N", "e5-structural", "-q", "capacity", "-l", "select=1",
             "-l", "walltime=12:00:00", "-W", f"depend=afterok:{dependency}",
             "-o", str(E4 / "logs"), "-v", f"REPO_ROOT={REPO}",
             str(E5 / "jobs" / "e5_analysis.pbs")],
            text=True,
        ).strip()
    else:
        report = subprocess.check_output(
            ["qsub", "-N", "e4-e5-report", "-q", "capacity", "-l", "select=1",
             "-l", "walltime=04:00:00", "-o", str(E4 / "logs"), "-v", f"REPO_ROOT={REPO}",
             str(E4 / "jobs" / "e4_e5_postprocess.pbs")],
            text=True,
        ).strip()
        e5 = subprocess.check_output(
            ["qsub", "-N", "e5-structural", "-q", "capacity", "-l", "select=1",
             "-l", "walltime=12:00:00", "-o", str(E4 / "logs"), "-v", f"REPO_ROOT={REPO}",
             str(E5 / "jobs" / "e5_analysis.pbs")],
            text=True,
        ).strip()
    jobs += [report, e5]
    (E4 / "scheduled_jobs.json").write_text(json.dumps({"c1": len(c1), "c4": len(c4), "jobs": jobs}, indent=2) + "\n")
    print("C1", len(c1), "C4", len(c4), "jobs", jobs)

if __name__ == "__main__":
    main()
