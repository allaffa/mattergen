#!/usr/bin/env python
"""Collect VASP single points (results/dft/<campaign>/<system>/<sample_id>/) into analysis/dft_results.csv
and compare with MLIP predictions on the same structures (force RMS and per-atom force components)."""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_e2 import configured_models, validate_ensemble_coverage

E2_ROOT = Path(__file__).resolve().parents[1]


def parse(d: Path) -> dict:
    from ase.io import read

    meta = json.load(open(d / "meta.json"))
    r = {"sample_id": meta["sample_id"], "campaign": d.parent.parent.name, "system_id": d.parent.name, "num_atoms": meta["num_atoms"]}
    if not (d / "DONE").exists():
        return r | {"dft_status": "failed" if (d / "FAILED").exists() else "pending"}
    cache = d / "parsed.json"
    if cache.exists():
        return json.load(open(cache))
    out = (d / "OUTCAR").read_text(errors="ignore")
    nelm = meta["incar"]["NELM"]
    steps = out.count("Iteration")
    converged = "aborting loop because EDIFF is reached" in out
    at = read(d / "vasprun.xml", format="vasp-xml", index=-1)
    f = at.get_forces()
    fn = np.linalg.norm(f, axis=1)
    np.save(d / "forces.npy", f)
    r |= {"dft_status": "ok" if converged else "unconverged", "scf_steps": steps, "nelm": nelm,
          "dft_energy": at.get_potential_energy(), "dft_energy_per_atom": at.get_potential_energy() / len(at),
          "dft_force_rms": float(np.sqrt((fn**2).mean())), "dft_force_max": float(fn.max())}
    json.dump(r, open(cache, "w"))
    return r


def summarize_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    """Agreement with DFT per model, best first."""
    rows = []
    for mod, g in pairs.groupby("model"):
        lf, ld = np.log10(g.force_rms.clip(1e-4)), np.log10(g.dft_force_rms.clip(1e-4))
        rows.append({"model": mod, "n": len(g), "mae_force_rms": (g.force_rms - g.dft_force_rms).abs().median(),
                     "median_ratio": (g.force_rms / g.dft_force_rms).median(), "spearman": g.force_rms.corr(g.dft_force_rms, method="spearman"),
                     "log10_rmse": float(np.sqrt(((lf - ld) ** 2).mean())),
                     "mae_energy_per_atom": (g.energy_per_atom - g.dft_energy_per_atom).abs().median()})
    return pd.DataFrame(rows).sort_values("log10_rmse")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dft-root", default=str(E2_ROOT / "results" / "dft"))
    ap.add_argument("--mlip-root", default=str(E2_ROOT / "results" / "mlip"))
    ap.add_argument("--out", default=str(E2_ROOT / "analysis"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dirs = [Path(p).parent for p in glob.glob(f"{args.dft_root}/*/*/*/meta.json")]
    dft = pd.DataFrame([parse(d) for d in dirs])
    dft.to_csv(out / "dft_results.csv", index=False)
    print(dft.groupby("campaign").dft_status.value_counts().unstack(fill_value=0).to_string())
    fs = glob.glob(f"{args.mlip_root}/*/*/*/*.csv")
    if not fs or "dft_force_rms" not in dft:
        return
    ml = pd.concat([pd.read_csv(f) for f in fs])
    converged = dft[dft.dft_status == "ok"]
    expected = {c: set(g.sample_id) for c, g in converged.groupby("campaign")}
    ml = ml[ml.sample_id.isin(converged.sample_id)]
    validate_ensemble_coverage(ml, expected, configured_models(), "MLIP-vs-DFT comparison")
    ml = ml[(ml.status == "ok") & ml.finite.astype(bool)]
    j = ml.merge(converged[["sample_id", "dft_force_rms", "dft_energy_per_atom"]], on="sample_id")
    ens = j.groupby(["sample_id", "campaign", "system_id"]).agg(force_rms=("force_rms", "median"), dft_force_rms=("dft_force_rms", "first"),
                                                               dft_energy_per_atom=("dft_energy_per_atom", "first")).reset_index()
    j = pd.concat([j, ens.assign(model="ensemble-median", energy_per_atom=np.nan)], ignore_index=True)
    j[["sample_id", "campaign", "system_id", "model", "force_rms", "dft_force_rms", "energy_per_atom", "dft_energy_per_atom"]].to_csv(out / "mlip_vs_dft_pairs.csv", index=False)
    summary = summarize_pairs(j)
    summary.to_csv(out / "mlip_vs_dft.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
