#!/usr/bin/env python
"""E2 analysis from saved MLIP (and, when present, DFT) single-point results.

Per (model, campaign, system): n evaluated, force_rms quantiles, fraction below thresholds, and the
C2-C1 / C3low-C1 / C3low-C2 differences of the median (bootstrap CI) and the Mann-Whitney U p-value.
Ensemble force_rms = median over MLIPs per structure (robust to single-model outliers).
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

E2_ROOT = Path(__file__).resolve().parents[1]
CAMPS = {"C1b_mattergen_nomask": "C1 MatterGen", "C2b_chemforcegen_nomask": "C2 ChemForceGen (no force)",
         "C3low_chemforcegen_nomask": "C3-low ChemForceGen (F=0.01)"}
THRESH = (0.05, 0.1, 0.2, 0.5, 1.0)
PAIRS = (("C2b_chemforcegen_nomask", "C1b_mattergen_nomask"), ("C3low_chemforcegen_nomask", "C1b_mattergen_nomask"),
         ("C3low_chemforcegen_nomask", "C2b_chemforcegen_nomask"))


def load_mlip(root: Path) -> pd.DataFrame:
    fs = glob.glob(str(root / "*" / "*" / "*" / "*.csv"))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def configured_models() -> set[str]:
    return set(yaml.safe_load(open(E2_ROOT / "configs" / "mlip_models.yaml"))["models"])


def expected_manifest_ids(manifests: list[Path], campaigns: set[str]) -> dict[str, set[str]]:
    expected = {}
    for manifest in manifests:
        m = pd.read_csv(manifest, keep_default_na=False, na_values=[""])
        m = m[m.campaign.isin(campaigns) & (m.generation_status == "success")
              & m.structure_path.notna() & (m.structure_frame >= 0)]
        for campaign, g in m.groupby("campaign"):
            expected.setdefault(campaign, set()).update(g.sample_id)
    return expected


def validate_ensemble_coverage(ml: pd.DataFrame, expected_ids: dict[str, set[str]], models: set[str], label: str) -> None:
    problems = []
    ok = ml[(ml.status == "ok") & ml.finite.astype(bool)]
    for campaign, ids in sorted(expected_ids.items()):
        g = ok[ok.campaign == campaign]
        actual = set(g.sample_id)
        missing = ids - actual
        extra_models = set(g.model) - models
        short = {sid: sorted(models - set(x.model)) for sid, x in g.groupby("sample_id") if set(x.model) != models}
        if missing or extra_models or short:
            problems.append((campaign, len(missing), sorted(extra_models), len(short)))
    if problems:
        raise RuntimeError(f"{label}: incomplete MLIP ensembles (campaign, missing samples, extra models, short samples): {problems}")


def boot_median_diff(a: np.ndarray, b: np.ndarray, n: int, rng) -> tuple[float, float]:
    d = [np.median(rng.choice(a, a.size)) - np.median(rng.choice(b, b.size)) for _ in range(n)]
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def describe(v: np.ndarray) -> dict:
    r = {"n": v.size}
    if v.size:
        r |= {"median": np.median(v), "mean": v.mean(), "p10": np.percentile(v, 10), "p25": np.percentile(v, 25),
              "p75": np.percentile(v, 75), "p90": np.percentile(v, 90)}
        r |= {f"frac_le_{t}": (v <= t).mean() for t in THRESH}
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mlip-root", default=str(E2_ROOT / "results" / "mlip"))
    ap.add_argument("--out", default=str(E2_ROOT / "analysis"))
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    from scipy.stats import mannwhitneyu

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    d = load_mlip(Path(args.mlip_root))
    d = d[d.campaign.isin(CAMPS)]
    manifests = [E2_ROOT.parent / "E1_chemical_fidelity" / "analysis" / "sample_manifest_primary.csv",
                 E2_ROOT / "analysis" / "sample_manifest_c3low.csv"]
    expected = expected_manifest_ids(manifests, set(CAMPS))
    validate_ensemble_coverage(d, expected, configured_models(), "E2 MLIP analysis")
    ok = d[(d.status == "ok") & d.finite.astype(bool)]
    status = d.groupby(["model", "campaign"]).status.value_counts().unstack(fill_value=0)
    status.to_csv(out / "mlip_status.csv")
    ens = ok.groupby(["sample_id", "campaign", "system_id", "chemical_outcome"]).force_rms.median().reset_index().assign(model="ensemble-median")
    ens.to_csv(out / "mlip_ensemble_force_rms.csv", index=False)
    allm = pd.concat([ok[["sample_id", "campaign", "system_id", "chemical_outcome", "model", "force_rms"]], ens], ignore_index=True)
    rng = np.random.default_rng(0)
    desc, comp = [], []
    for subset, sel in (("all", allm), ("exact_only", allm[allm.chemical_outcome == "exact"])):
        for (mod, sid), g in list(sel.groupby(["model", "system_id"])) + [((m, "ALL"), x) for m, x in sel.groupby("model")]:
            vals = {c: g[g.campaign == c].force_rms.to_numpy() for c in CAMPS}
            for c, v in vals.items():
                desc.append({"subset": subset, "model": mod, "system_id": sid, "campaign": c} | describe(v))
            for a, b in PAIRS:
                va, vb = vals[a], vals[b]
                if va.size and vb.size:
                    lo, hi = boot_median_diff(va, vb, args.n_boot if sid == "ALL" or mod == "ensemble-median" else 200, rng)
                    comp.append({"subset": subset, "model": mod, "system_id": sid, "a": a, "b": b,
                                 "median_a": np.median(va), "median_b": np.median(vb), "median_diff": np.median(va) - np.median(vb),
                                 "ci_lo": lo, "ci_hi": hi, "mwu_p": mannwhitneyu(va, vb).pvalue})
    pd.DataFrame(desc).to_csv(out / "force_rms_by_model_campaign_system.csv", index=False)
    pd.DataFrame(comp).to_csv(out / "force_rms_comparisons.csv", index=False)
    e = pd.DataFrame(desc)
    e = e[(e.model == "ensemble-median") & (e.subset == "all")]
    print(e.pivot(index="system_id", columns="campaign", values="median").round(3).to_string())
    print(status.to_string())


if __name__ == "__main__":
    main()
