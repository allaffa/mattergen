#!/usr/bin/env python
"""Record PBS and sampling resource usage for E4/E5."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent.parent


def _jobs() -> list[str]:
    jobs = []
    for line in (ROOT / "scheduled_jobs.txt").read_text().splitlines():
        jobs.append(line.split(".")[0])
    dynamic = ROOT / "scheduled_jobs.json"
    if dynamic.exists():
        metadata = json.loads(dynamic.read_text())
        jobs.extend(str(x).split(".")[0] for x in metadata.get("jobs", []))
        jobs.extend(str(x).split(".")[0] for x in metadata.get("attempted_jobs", []))
    return sorted(set(jobs))


def main() -> None:
    rows = []
    for job in _jobs():
        result = subprocess.run(["qstat", "-x", "-f", job], text=True, capture_output=True)
        if result.returncode:
            continue
        fields = {}
        for line in result.stdout.splitlines():
            if "=" not in line:
                continue
            key, value = line.strip().split("=", 1)
            if key.strip() in {
                "Job_Name", "queue", "job_state", "Exit_status", "resources_used.walltime",
                "Resource_List.nodect", "Resource_List.walltime",
            }:
                fields[key.strip()] = value.strip()
        fields["job"] = job
        rows.append(fields)
    out = ROOT / "reproducibility"
    out.mkdir(parents=True, exist_ok=True)
    notes = json.loads((ROOT / "scheduled_jobs.json").read_text()).get("notes", {})
    for row in rows:
        if row["job"] in notes:
            row["note"] = notes[row["job"]]
    (out / "resource_summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    print("recorded", len(rows), "jobs")


if __name__ == "__main__":
    main()
