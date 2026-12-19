#!/usr/bin/env python
"""Stratified DFT subset: per (campaign, system), N structures drawn at random among structurally valid
samples with the exact requested chemical system (DFT validates near-equilibrium behaviour, not chemistry).
Deterministic (seeded); writes configs/dft_subset.csv consumed by make_vasp_inputs.py."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

E2_ROOT = Path(__file__).resolve().parents[1]
E1_ROOT = E2_ROOT.parent / "E1_chemical_fidelity"
SOURCES = {  # campaign -> (manifest, root the structure paths are relative to)
    "C1b_mattergen_nomask": (E1_ROOT / "analysis" / "sample_manifest_primary.csv", E1_ROOT),
    "C2b_chemforcegen_nomask": (E1_ROOT / "analysis" / "sample_manifest_primary.csv", E1_ROOT),
    "C3low_chemforcegen_nomask": (E2_ROOT / "analysis" / "sample_manifest_c3low.csv", E2_ROOT),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=25, help="structures per (campaign, system)")
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--max-atoms", type=int, default=20)
    ap.add_argument("--out", default=str(E2_ROOT / "configs" / "dft_subset.csv"))
    args = ap.parse_args()
    rows = []
    for camp, (man, root) in SOURCES.items():
        m = pd.read_csv(man, keep_default_na=False, na_values=[""])
        m = m[(m.campaign == camp) & (m.chemical_outcome == "exact") & m.structural_valid.astype(bool)
              & (m.structure_frame >= 0) & (m.num_atoms <= args.max_atoms)]
        for sid, g in m.groupby("system_id"):
            rng = np.random.default_rng([args.seed, int(sid[1:]), sum(map(ord, camp))])
            pick = g.iloc[rng.permutation(len(g))[: args.per_cell]]
            rows.append(pick[["sample_id", "campaign", "system_id", "requested_system", "num_atoms", "structure_path", "structure_frame"]]
                        .assign(root=str(root), n_eligible=len(g)))
    sub = pd.concat(rows).sort_values(["campaign", "system_id", "sample_id"])
    sub.to_csv(args.out, index=False)
    print(sub.groupby(["campaign", "system_id"]).size().unstack(0).to_string())
    print(f"{len(sub)} structures, {sub.num_atoms.sum()} atoms -> {args.out}")


if __name__ == "__main__":
    main()
