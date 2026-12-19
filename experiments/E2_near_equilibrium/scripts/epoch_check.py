#!/usr/bin/env python
"""Checkpoint check across epochs (E2 C2/C3-low) on identical seeds (batch 0 of every system).
Epoch 71 = the E2 campaigns; other epochs = C2ep<N>/C3lowep<N> campaigns found in results/mlip*/.
Uses the same 20-MLIP ensemble median and geometry descriptors as the main E2 analysis."""
from __future__ import annotations

import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd

E2 = Path(__file__).resolve().parents[1]
BASE = {"C2 (no force)": "C2b_chemforcegen_nomask", "C3-low (0.01 eV/Å)": "C3low_chemforcegen_nomask"}
PREFIX = {"C2 (no force)": "C2", "C3-low (0.01 eV/Å)": "C3low"}
REF = "C1b_mattergen_nomask"
N_MLIP = 20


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


def campaign_epoch(c: str) -> int | None:
    if c in BASE.values():
        return 71
    m = re.match(r"(C2|C3low)ep(\d+)_chemforcegen_nomask$", c)
    return int(m.group(2)) if m else None


def validate_ensemble_coverage(ens: pd.DataFrame, expected: dict[str, set[str]], n_mlip: int = N_MLIP) -> None:
    incomplete = []
    for campaign, ids in sorted(expected.items()):
        g = ens[ens.campaign == campaign].set_index("sample_id")
        missing = ids - set(g.index)
        short = set(g.index[g.n_mlip < n_mlip])
        extra = set(g.index[g.n_mlip > n_mlip])
        if missing or short or extra:
            incomplete.append((campaign, len(missing), len(short), len(extra)))
    if incomplete:
        raise RuntimeError(f"incomplete MLIP ensemble coverage; expected {n_mlip} models/sample: {incomplete}")


def main():
    ml = pd.concat([pd.read_csv(f) for f in glob.glob(str(E2 / "results" / "mlip*" / "*" / "*" / "*" / "*.csv"))
                    if "mlip_smoke" not in f], ignore_index=True)
    ml = ml[(ml.status == "ok") & ml.finite.astype(bool)]
    ml = ml[ml.sample_id.str[-5:].astype(int) < 125]
    ml["seed_key"] = ml.system_id + "-" + ml.sample_id.str[-5:]
    ens = ml.groupby(["sample_id", "seed_key", "campaign", "system_id"]).agg(force_rms=("force_rms", "median"), n_mlip=("model", "nunique")).reset_index()
    expected = {}
    for man in [E2.parent / "E1_chemical_fidelity" / "analysis" / "sample_manifest_primary.csv",
                E2 / "analysis" / "sample_manifest_c3low.csv",
                *sorted((E2 / "analysis").glob("sample_manifest_ep*.csv"))]:
        if not man.exists():
            continue
        m = pd.read_csv(man, keep_default_na=False, na_values=[""])
        m = m[m.sample_id.str[-5:].astype(int) < 125]
        expected.update({c: set(g.sample_id) for c, g in m.groupby("campaign")})
    selected = {REF, *BASE.values(), *(c for c in ml.campaign.unique() if campaign_epoch(c) is not None)}
    validate_ensemble_coverage(ens, {c: ids for c, ids in expected.items() if c in selected})
    geo = [pd.read_csv(E2 / "analysis" / "geometry_descriptors.csv")[["sample_id", "dmin"]]]
    for man in sorted((E2 / "analysis").glob("sample_manifest_ep*.csv")):
        cache = man.with_name(man.name.replace("sample_manifest_", "dmin_"))
        if not cache.exists():
            dmin_table(man, E2).to_csv(cache, index=False)
        geo.append(pd.read_csv(cache))
    ens = ens.merge(pd.concat(geo, ignore_index=True).drop_duplicates("sample_id"), on="sample_id", how="left")
    ens["epoch"] = ens.campaign.map(campaign_epoch)
    ens.to_csv(E2 / "analysis" / "epoch_check_samples.csv", index=False)

    def stats(v):
        return {"n": len(v), "median": v.force_rms.median(), "frac_le_0.5": (v.force_rms <= 0.5).mean(),
                "frac_gt_5": (v.force_rms > 5).mean(), "frac_dmin_lt_1.5": (v.dmin < 1.5).mean()}

    rows = [{"campaign": "C1 MatterGen", "epoch": "-"} | stats(ens[ens.campaign == REF])]
    pairs = []
    for lab in BASE:
        camps = sorted({c for c in ens.campaign.unique() if c.startswith(PREFIX[lab]) and campaign_epoch(c) is not None
                        and (c == BASE[lab] or c.startswith(PREFIX[lab] + "ep"))}, key=campaign_epoch)
        for c in camps:
            rows.append({"campaign": lab, "epoch": campaign_epoch(c)} | stats(ens[ens.campaign == c]))
        rng = np.random.default_rng(0)
        for a, b in zip(camps[:-1], camps[1:]):
            x = pd.concat([ens[ens.campaign == a].set_index("seed_key").force_rms.rename("a"),
                           ens[ens.campaign == b].set_index("seed_key").force_rms.rename("b")], axis=1).dropna()
            r = np.log10(x.b / x.a)
            bs = [np.median(rng.choice(r, r.size)) for _ in range(2000)]
            pairs.append({"campaign": lab, "from_epoch": campaign_epoch(a), "to_epoch": campaign_epoch(b), "n_paired": len(x),
                          "median_log10_ratio": np.median(r), "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5),
                          "median_force_factor": 10 ** np.median(r), "frac_seeds_lower": (x.b < x.a).mean()})
    t = pd.DataFrame(rows)
    t.to_csv(E2 / "analysis" / "epoch_check_summary.csv", index=False)
    p = pd.DataFrame(pairs)
    p.to_csv(E2 / "analysis" / "epoch_check_pairs.csv", index=False)
    print(t.round(3).to_string(index=False))
    print(p.round(3).to_string(index=False))
    s = ens[ens.epoch.notna()].pivot_table(index="system_id", columns=["campaign"], values="force_rms", aggfunc="median")
    s = s[sorted(s.columns, key=lambda c: (not c.startswith("C2"), campaign_epoch(c)))]
    print(s.round(2).rename(columns=lambda c: c.replace("_chemforcegen_nomask", "")).to_string())


if __name__ == "__main__":
    main()
