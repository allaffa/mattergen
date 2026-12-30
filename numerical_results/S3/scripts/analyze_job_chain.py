from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    previous = -1
    for allocation, expected in enumerate((25, 50, 75), start=1):
        path = args.root / f"allocation-{allocation}/raw/checkpoints/last.ckpt"
        payload = torch.load(path, map_location="cpu")
        step = int(payload["global_step"])
        rows.append({
            "allocation": allocation,
            "expected_global_step": expected,
            "global_step": step,
            "monotonic": step > previous,
            "optimizer_restored": bool(payload.get("optimizer_states")),
            "scheduler_restored": bool(payload.get("scheduler_states")),
            "checkpoint_bytes": path.stat().st_size,
        })
        previous = step
    table = pd.DataFrame(rows)
    valid = all(row["monotonic"] and row["global_step"] == row["expected_global_step"] for row in rows)
    result = {"chain_success": valid, "allocations": rows}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "job_chain.json").write_text(json.dumps(result, indent=2) + "\n")
    table.to_csv(args.out / "job_chain.csv", index=False)
    table.to_latex(args.out / "job_chain.tex", index=False, escape=True)


if __name__ == "__main__":
    main()
