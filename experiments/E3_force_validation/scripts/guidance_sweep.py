#!/usr/bin/env python
"""Effect of the classifier-free guidance scale on force control (plan configs/guidance/, structures results_guidance/).

`manifest` aggregates and audits the generated batches. `analyze` scores them with four OMat24-trained MLIPs and compares
every scale with the production scale of 2.0 on the same seeds (batch 0 of the E3 campaigns). Guidance acts on the chemical
system and the force target together, so chemical fidelity is reported next to the force error."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

E3_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E3_ROOT.parent / "E1_chemical_fidelity" / "scripts"))
from e1lib.analysis import build_full_manifest  # noqa: E402
from run_generation import read_plan  # noqa: E402

MODELS = ("uma-s-1p2-omat", "uma-s-1p2p1-omat", "mace-omat-0-small", "mace-omat-0-medium")
PRODUCTION_SCALE = 2.0
MANIFEST = E3_ROOT / "analysis" / "sample_manifest_guidance.csv"
KEYS = ["target", "system_id", "index"]


def campaigns() -> dict[str, tuple[float, float]]:
    cfg = json.loads((E3_ROOT / "configs" / "guidance" / "plan_config_E3G.json").read_text())["campaigns"]
    return {name: (c["property_values"]["force_rms"], c["guidance_scale"]) for name, c in cfg.items()}


def manifest() -> None:
    cfg = json.loads((E3_ROOT / "configs" / "guidance" / "plan_config_E3G.json").read_text())
    plan = read_plan(E3_ROOT / "configs" / "guidance" / "sample_plan_E3G.csv")
    table, audit = build_full_manifest(E3_ROOT / "results_guidance", cfg, [r for rows in plan.values() for r in rows], list(campaigns()))
    problems = {k: len(audit[k]) for k in ("missing", "duplicates", "unexpected")}
    print(len(table), "samples;", problems)
    if any(problems.values()):
        raise SystemExit("incomplete generation")
    table.to_csv(MANIFEST, index=False)


def load(root: Path, info: dict[str, tuple[float, float]], batch0_only: bool) -> pd.DataFrame:
    parts = [pd.read_csv(f) for m in MODELS for c in info for f in sorted((root / m / c).glob("*/batch_0000.csv" if batch0_only else "*/*.csv"))]
    d = pd.concat(parts, ignore_index=True)
    d["failed"] = (d.status != "ok") | (d.finite.astype(str) != "True")
    d = d.groupby(["sample_id", "campaign", "system_id", "chemical_outcome"]).agg(
        force_rms=("force_rms", "median"), n_models=("failed", "size"), failed=("failed", "any")).reset_index()
    if not (d.n_models == len(MODELS)).all():
        raise RuntimeError(f"incomplete MLIP coverage under {root}")
    # A structure that any MLIP cannot evaluate (collapsed cell) counts as a miss: infinite force, never dropped.
    d["force_rms"] = d.force_rms.where(~d.failed, np.inf)
    return d.assign(
        target=d.campaign.map(lambda c: info[c][0]), scale=d.campaign.map(lambda c: info[c][1]),
        index=d.sample_id.str.extract(r"(\d+)$", expand=False).astype(int))


def check_coverage(d: pd.DataFrame, configured: list[tuple[float, float]]) -> None:
    """Every configured (target, scale) needs its 1,000 structures; a combination without any result counts as zero."""
    counts = d.groupby(["target", "scale"]).size()
    counts = counts.reindex(counts.index.union(pd.MultiIndex.from_tuples(configured, names=counts.index.names)), fill_value=0)
    if not (counts == 1000).all():
        raise RuntimeError(f"unexpected sample counts: {counts[counts != 1000].to_dict()}")


def analyze(n_boot: int) -> None:
    sweep = campaigns()
    production = {name: (t, PRODUCTION_SCALE) for name, t in {
        "C3f010_chemforcegen_nomask": 0.1, "C3f050_chemforcegen_nomask": 0.5, "C3f100_chemforcegen_nomask": 1.0, "C3f200_chemforcegen_nomask": 2.0}.items()}
    d = pd.concat([load(E3_ROOT / "results" / "mlip_guidance", sweep, False), load(E3_ROOT / "results" / "mlip", production, True)], ignore_index=True)
    d["log_error"] = np.log10(d.force_rms / d.target).abs()
    d["hit"], d["exact"] = d.log_error <= np.log10(2), d.chemical_outcome == "exact"
    d["exact_and_hit"] = d.hit & d.exact
    check_coverage(d, [*sweep.values(), *production.values()])
    reference = d[d.scale == PRODUCTION_SCALE].set_index(KEYS)
    if not np.isfinite(reference.force_rms).all():
        raise RuntimeError("the reference scale contains structures without a force")
    rng, rows = np.random.default_rng(0), []
    for scale, g_scale in d.groupby("scale"):
        for target, g in [*g_scale.groupby("target"), ("all", g_scale)]:
            ref = reference.loc[pd.MultiIndex.from_frame(g[KEYS])]
            delta = g.log_error.to_numpy() - ref.log_error.to_numpy()
            both = g.exact_and_hit.to_numpy().astype(float) - ref.exact_and_hit.to_numpy()
            boot = rng.integers(0, len(g), (n_boot, len(g)))
            lo, hi = np.percentile(np.median(delta[boot], axis=1), [2.5, 97.5])
            half = 1.96 * both.std() / np.sqrt(len(both))
            rows.append({"guidance_scale": scale, "target_force_rms": target, "n": len(g), "n_not_evaluable": int(np.isinf(g.force_rms).sum()), "median_force": g.force_rms.median(),
                         "median_log_error": g.log_error.median(), "typical_fold_error": 10 ** g.log_error.median(),
                         "frac_within_2x": g.hit.mean(), "frac_exact_chemistry": g.exact.mean(), "frac_exact_and_within_2x": g.exact_and_hit.mean(),
                         "paired_log_error_change": np.median(delta), "change_ci_lo": lo, "change_ci_hi": hi,
                         "exact_and_within_2x_change": both.mean(), "ew_change_ci_lo": both.mean() - half, "ew_change_ci_hi": both.mean() + half})
    table = pd.DataFrame(rows)
    table.to_csv(E3_ROOT / "analysis" / "guidance_sweep.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["manifest", "analyze"])
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    manifest() if a.action == "manifest" else analyze(a.n_boot)
