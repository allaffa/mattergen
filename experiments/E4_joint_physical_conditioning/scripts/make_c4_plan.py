#!/usr/bin/env python
"""Create C4's 2,500 force-only samples with C3-matched aggregate atom counts."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
E3_PLAN = ROOT.parent / "E3_force_validation" / "configs" / "sample_plan_E3.csv"
OUT = ROOT / "configs" / "sample_plan_E4V1.csv"
TARGETS = ("C4f001_force_only", "C4f010_force_only", "C4f050_force_only", "C4f100_force_only", "C4f200_force_only")


def main() -> None:
    source = pd.read_csv(E3_PLAN)
    rng = np.random.default_rng(20261227)
    chosen = source.iloc[rng.choice(len(source), size=500, replace=False)]
    campaign_seed = np.random.default_rng(20261227)
    rows = []
    for batch in range(4):
        for index_in_batch, count in enumerate(chosen.num_atoms.iloc[batch * 125 : (batch + 1) * 125]):
            index = batch * 125 + index_in_batch
            seed = int(campaign_seed.integers(0, 2**31 - 1))
            rows.append(
                {
                    "system_id": "M1",  # Organization key only; chemistry is omitted from every conditioning batch.
                    "index": index,
                    "num_atoms": int(count),
                    "seed": seed,
                    "batch_index": batch,
                    "index_in_batch": index_in_batch,
                    "batch_seed": 3100000000 + batch,
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    audit = {
        "n_rows_per_campaign": len(out),
        "n_requested_total": len(out) * len(TARGETS),
        "source_rows": len(source),
        "source_sample_median": float(source.num_atoms.median()),
        "c4_median": float(chosen.num_atoms.median()),
        "source_sample_mean": float(source.num_atoms.mean()),
        "c4_mean": float(chosen.num_atoms.mean()),
        "seed": 20261227,
    }
    (ROOT / "configs" / "c4_plan_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
