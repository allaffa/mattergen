from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def qstat(job_id: str) -> dict:
    result = subprocess.run(["qstat", "-x", "-f", job_id], text=True, capture_output=True)
    if result.returncode:
        return {"job_id": job_id, "scheduler_query_error": result.stderr.strip()}
    fields = {}
    for line in result.stdout.splitlines():
        if " = " not in line:
            continue
        key, value = line.strip().split(" = ", 1)
        if key in {"Job Id", "job_state", "Exit_status", "resources_used.walltime", "qtime", "stime", "comp_time"}:
            fields[key] = value
    return fields


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("numerical_results"))
    args = parser.parse_args()
    updated = 0
    for manifest_path in args.root.glob("**/job_manifest.json"):
        manifest = json.loads(manifest_path.read_text())
        job_id = str(manifest.get("job_id", "")).split(".")[0]
        if not job_id.isdigit():
            continue
        record = qstat(job_id)
        if record.get("job_state") != "F" and record.get("Exit_status") is None:
            continue
        (manifest_path.parent / "scheduler_result.json").write_text(json.dumps(record, indent=2) + "\n")
        updated += 1
    print(updated)


if __name__ == "__main__":
    main()
