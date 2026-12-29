#!/usr/bin/env python
"""Prepare manifests and the DFT subset for the corrected-v1 E1-E3 rerun."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
E1 = REPO / "experiments" / "E1_chemical_fidelity"
E3 = REPO / "experiments" / "E3_force_validation"
sys.path.insert(0, str(E1 / "scripts"))
from e1lib.analysis import build_full_manifest  # noqa: E402
from run_generation import read_plan  # noqa: E402

MODEL = E1 / "checkpoints" / "chemforcegen_corrected_v1"
E1_RESULTS = E1 / "results_corrected_v1"
E3_RESULTS = E3 / "results_corrected_v1"
E1_CONFIG = E1 / "configs" / "corrected_v1" / "plan_config_E1V1.json"
E3_CONFIG = E3 / "configs" / "corrected_v1" / "plan_config_E3V1.json"
E1_PLAN = E1 / "configs" / "corrected_v1" / "sample_plan_E1V1.csv"
# E1V1 and E3V1 share the same seed/atom-count plan.
E3_PLAN = E1_PLAN
OUT = E3 / "corrected_v1"


def manifest(config_path: Path, plan_path: Path, results: Path, out: Path) -> pd.DataFrame:
    cfg = json.loads(config_path.read_text())
    rows = [row for group in read_plan(plan_path).values() for row in group]
    table, audit = build_full_manifest(results, cfg, rows, list(cfg["campaigns"]))
    bad = {key: len(audit[key]) for key in ("missing", "duplicates", "unexpected")}
    if any(bad.values()):
        raise RuntimeError(f"incomplete generation at {results}: {bad}")
    table.to_csv(out, index=False)
    return table


def subset() -> Path:
    e1 = pd.read_csv(E1 / "analysis_corrected_v1" / "sample_manifest.csv", keep_default_na=False)
    e3 = pd.read_csv(E3 / "analysis_corrected_v1" / "sample_manifest.csv", keep_default_na=False)
    frames = [
        (e1[e1.campaign == "C2b_chemforcegen_nomask"], E1),
        (e3, E3),
    ]
    chosen = []
    for frame, _root in frames:
        eligible = frame[
            (frame.chemical_outcome == "exact")
            & frame.structural_valid.astype(bool)
            & (frame.structure_frame >= 0)
            & (frame.num_atoms <= 20)
        ]
        for (campaign, sid), group in eligible.groupby(["campaign", "system_id"]):
            rng = np.random.default_rng([20261226, int(sid[1:]), sum(map(ord, campaign))])
            pick = group.iloc[rng.permutation(len(group))[:25]]
            chosen.append(
                pick[
                    [
                        "sample_id",
                        "campaign",
                        "system_id",
                        "requested_system",
                        "num_atoms",
                        "structure_path",
                        "structure_frame",
                    ]
                ].assign(root=str(_root), n_eligible=len(group))
            )
    result = pd.concat(chosen).sort_values(["campaign", "system_id", "sample_id"])
    out = OUT / "configs" / "dft_subset.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)
    if len(result) != 1200:
        raise RuntimeError(f"expected 1,200 DFT samples (6 campaigns x 8 x 25), got {len(result)}")
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (E1 / "analysis_corrected_v1").mkdir(parents=True, exist_ok=True)
    (E3 / "analysis_corrected_v1").mkdir(parents=True, exist_ok=True)
    e1 = manifest(E1_CONFIG, E1_PLAN, E1_RESULTS, E1 / "analysis_corrected_v1" / "sample_manifest.csv")
    e3 = manifest(E3_CONFIG, E3_PLAN, E3_RESULTS, E3 / "analysis_corrected_v1" / "sample_manifest.csv")
    if len(e1) != 8000 or len(e3) != 20000:
        raise RuntimeError(f"unexpected manifest lengths E1={len(e1)}, E3={len(e3)}")
    (OUT / "provenance.json").write_text(
        json.dumps(
            {
                "model": str(MODEL),
                "checkpoint": str(MODEL / "checkpoints" / "last.ckpt"),
                "sha256": (MODEL / "SHA256SUMS").read_text().split()[0],
                "e1_samples": len(e1),
                "e3_samples": len(e3),
            },
            indent=2,
        )
        + "\n"
    )
    dft = subset()
    print(f"E1={len(e1)} E3={len(e3)} DFT={len(pd.read_csv(dft))}")


if __name__ == "__main__":
    main()
