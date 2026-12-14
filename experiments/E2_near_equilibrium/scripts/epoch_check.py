#!/usr/bin/env python
"""Checkpoint check: epoch 47 vs epoch 71 (E2 C2/C3-low) on identical seeds (batch 0 of every system).
Uses the same 20-MLIP ensemble median and geometry descriptors as the main E2 analysis."""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

E2 = Path(__file__).resolve().parents[1]
PAIRS = {"C2 (no force)": ("C2b_chemforcegen_nomask", "C2ep47_chemforcegen_nomask"),
         "C3-low (0.01 eV/Å)": ("C3low_chemforcegen_nomask", "C3lowep47_chemforcegen_nomask")}
REF = "C1b_mattergen_nomask"


def dmin_table(manifest: Path, root: Path) -> pd.DataFrame:
    import ase.io
    from ase.neighborlist import neighbor_list

    m = pd.read_csv(manifest, keep_default_na=False, na_values=[""])
    m = m[m.structure_frame >= 0]
    rows = []
    for sp, g in m.groupby("structure_path"):
        fr = ase.io.read(root / sp, index=":", format="extxyz")
        for r in g.itertuples():
            _, d = neighbor_list("id", fr[int(r.structure_frame)], 6.0)
            rows.append({"sample_id": r.sample_id, "dmin": d.min() if len(d) else np.nan})
    return pd.DataFrame(rows)


def main():
    ml = pd.concat([pd.read_csv(f) for f in glob.glob(str(E2 / "results" / "mlip*" / "*" / "*" / "*" / "*.csv"))
                    if "mlip_smoke" not in f], ignore_index=True)
    ml = ml[(ml.status == "ok") & ml.finite.astype(bool)]
    ml["seed_key"] = ml.system_id + "-" + ml.sample_id.str[-5:]
    ml = ml[ml.sample_id.str[-5:].astype(int) < 125]
    ens = ml.groupby(["sample_id", "seed_key", "campaign", "system_id"]).force_rms.median().reset_index()
    geo = pd.read_csv(E2 / "analysis" / "geometry_descriptors.csv")
    ep = E2 / "analysis" / "sample_manifest_ep47.csv"
    if ep.exists():
        geo = pd.concat([geo[["sample_id", "dmin"]], dmin_table(ep, E2)], ignore_index=True)
    ens = ens.merge(geo[["sample_id", "dmin"]], on="sample_id", how="left")
    ens.to_csv(E2 / "analysis" / "epoch_check_samples.csv", index=False)
    rows = []
    ref = ens[ens.campaign == REF]
    rows.append({"campaign": "C1 MatterGen", "epoch": "-", "n": len(ref), "median": ref.force_rms.median(),
                 "frac_le_0.5": (ref.force_rms <= 0.5).mean(), "frac_gt_5": (ref.force_rms > 5).mean(), "frac_dmin_lt_1.5": (ref.dmin < 1.5).mean()})
    for lab, (c71, c47) in PAIRS.items():
        for epoch, c in (("47", c47), ("71", c71)):
            v = ens[ens.campaign == c]
            rows.append({"campaign": lab, "epoch": epoch, "n": len(v), "median": v.force_rms.median(), "frac_le_0.5": (v.force_rms <= 0.5).mean(),
                         "frac_gt_5": (v.force_rms > 5).mean(), "frac_dmin_lt_1.5": (v.dmin < 1.5).mean()})
        a, b = ens[ens.campaign == c47].set_index("seed_key").force_rms, ens[ens.campaign == c71].set_index("seed_key").force_rms
        j = pd.concat([a.rename("ep47"), b.rename("ep71")], axis=1).dropna()
        r = np.log10(j.ep71 / j.ep47)
        rng = np.random.default_rng(0)
        bs = [np.median(rng.choice(r, r.size)) for _ in range(2000)]
        print(f"{lab}: paired seeds {len(j)}, median log10(F71/F47) = {np.median(r):+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}], "
              f"F71<F47 in {(j.ep71 < j.ep47).mean():.1%} of seeds")
    t = pd.DataFrame(rows)
    t.to_csv(E2 / "analysis" / "epoch_check_summary.csv", index=False)
    print(t.round(3).to_string(index=False))
    s = ens[ens.campaign.isin([c for p in PAIRS.values() for c in p])].pivot_table(index="system_id", columns="campaign", values="force_rms", aggfunc="median")
    print(s.round(2).to_string())


if __name__ == "__main__":
    main()
