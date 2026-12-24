#!/usr/bin/env python
"""Aggregate Aurora MLIP evaluations for the E3 force-response experiment."""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import mannwhitneyu

E3_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = E3_ROOT.parents[1]
E2_ROOT = REPO_ROOT / "experiments" / "E2_near_equilibrium"
E2_ANALYSIS = E2_ROOT / "analysis"
MODEL_CONFIG = E2_ROOT / "configs" / "mlip_models.yaml"

CAMPAIGNS = {
    "C3low_chemforcegen_nomask": 0.01,
    "C3f010_chemforcegen_nomask": 0.10,
    "C3f050_chemforcegen_nomask": 0.50,
    "C3f100_chemforcegen_nomask": 1.00,
    "C3f200_chemforcegen_nomask": 2.00,
}
SYSTEMS = ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"]
THRESHOLDS = (0.05, 0.1, 0.2, 0.5, 1.0)
TRAINED_MODEL_CONFIG = REPO_ROOT / "experiments" / "E1_chemical_fidelity" / "checkpoints" / "chemforcegen" / "config.yaml"
OMAT24_STATS = E3_ROOT / "analysis" / "omat24"
COVERAGE = pd.read_csv(OMAT24_STATS / "coverage_summary.csv")
# A target is out-of-distribution (OOD) if it is more than 3 standard deviations from the training mean of
# log10(force_rms), or if fewer than 0.1% of the training configurations lie beyond it.
OOD_ABS_Z = 3.0
OOD_TAIL_FRACTION = 1e-3
# Unconditioned E2 campaigns on the same seeds, used as references in the cross-target comparison.
REFERENCES = {"C2b_chemforcegen_nomask": "ChemForceGen, no force condition", "C1b_mattergen_nomask": "MatterGen"}


def load_mlip(root: Path) -> pd.DataFrame:
    paths = sorted(glob.glob(str(root / "*" / "*" / "*" / "*.csv")))
    if not paths:
        raise FileNotFoundError(f"No MLIP evaluation CSV files under {root}")
    return pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)


def configured_models() -> set[str]:
    cfg = yaml.safe_load(MODEL_CONFIG.read_text())["models"]
    return set(cfg)


def expected_ids(manifest_paths: list[Path]) -> dict[str, set[str]]:
    expected: dict[str, set[str]] = {}
    for path in manifest_paths:
        manifest = pd.read_csv(path, keep_default_na=False, na_values=[""])
        manifest = manifest[
            manifest.campaign.isin(CAMPAIGNS)
            & (manifest.generation_status == "success")
            & manifest.structure_path.notna()
            & (manifest.structure_frame >= 0)
        ]
        for campaign, rows in manifest.groupby("campaign"):
            expected.setdefault(campaign, set()).update(rows.sample_id)
    return expected


def validate_coverage(data: pd.DataFrame, expected: dict[str, set[str]], models: set[str]) -> None:
    problems = []
    finite = pd.to_numeric(data.finite, errors="coerce").fillna(0).astype(bool)
    ok = data[(data.status == "ok") & finite]
    expected_models = set(models)
    for campaign, sample_ids in sorted(expected.items()):
        actual = set(ok[ok.campaign == campaign].sample_id)
        missing = sample_ids - actual
        campaign_rows = ok[ok.campaign == campaign]
        incomplete = [
            sample_id
            for sample_id, rows in campaign_rows.groupby("sample_id")
            if set(rows.model) != expected_models
        ]
        unexpected_models = set(campaign_rows.model) - expected_models
        if missing or incomplete or unexpected_models:
            problems.append(
                {
                    "campaign": campaign,
                    "missing_samples": len(missing),
                    "incomplete_ensembles": len(incomplete),
                    "unexpected_models": sorted(unexpected_models),
                }
            )
    if problems:
        raise RuntimeError(f"Incomplete E3 MLIP coverage: {problems}")


def classify_targets() -> pd.DataFrame:
    """Position of every force target in the OMat24 training distribution, with its ID/OOD class."""
    embeddings = yaml.safe_load(TRAINED_MODEL_CONFIG.read_text())["model_module"]["diffusion_module"]["model"]["property_embeddings"]
    scaler = embeddings["force_rms"]["scaler"]
    assert scaler["log10_transform"], "force_rms scaler is expected to act on log10(force_rms)"
    stats = json.loads((OMAT24_STATS / "omat24_force_rms_global.json").read_text())
    hist = np.asarray(stats["splits"]["train"]["hist_log10_force_rms"])
    upper_edges = np.asarray(stats["log10_edges"])[1:]
    with np.load(OMAT24_STATS / "omat24_force_rms_values.npz") as values:
        per_system = np.concatenate([values[f"train/{sid}/force_rms"] for sid in SYSTEMS])
    rows = []
    for campaign, target in CAMPAIGNS.items():
        z = (np.log10(target) - scaler["means"]) / scaler["stds"]
        below = hist[upper_edges <= np.log10(target) + 1e-9].sum() / hist.sum()
        ood = abs(z) > OOD_ABS_Z or min(below, 1 - below) < OOD_TAIL_FRACTION
        rows.append(
            {
                "campaign": campaign,
                "target_force_rms": target,
                "z_log10_force_rms": z,
                "train_fraction_at_or_below": below,
                "n_train_e3_systems_at_or_below": int((per_system <= target).sum()),
                "distribution_class": "out-of-distribution" if ood else "in-distribution",
            }
        )
    return pd.DataFrame(rows)


def describe(values: np.ndarray) -> dict:
    result = {"n": int(values.size)}
    if not values.size:
        return result
    result.update(
        {
            "median": float(np.median(values)),
            "mean": float(np.mean(values)),
            "p10": float(np.percentile(values, 10)),
            "p25": float(np.percentile(values, 25)),
            "p75": float(np.percentile(values, 75)),
            "p90": float(np.percentile(values, 90)),
        }
    )
    result.update(
        {f"frac_le_{threshold}": float((values <= threshold).mean()) for threshold in THRESHOLDS}
    )
    return result


def add_aggregate_rows(
    data: pd.DataFrame, subset: str
) -> list[dict]:
    rows = []
    system_rows = list(data.groupby(["model", "system_id"]))
    system_rows += [((model, "ALL"), values) for model, values in data.groupby("model")]
    for key, values in system_rows:
        model, system_id = key
        for campaign, campaign_values in values.groupby("campaign"):
            rows.append(
                {
                    "subset": subset,
                    "model": model,
                    "system_id": system_id,
                    "campaign": campaign,
                }
                | describe(campaign_values.force_rms.to_numpy())
            )
    return rows


def log_error_row(force: np.ndarray, target: np.ndarray, n_boot: int, rng) -> dict:
    """Primary metric: median |log10(measured/target)|; symmetric in over- and undershoot, in dex."""
    signed = np.log10(force / target)
    error = np.abs(signed)
    boot = [np.median(rng.choice(error, error.size)) for _ in range(n_boot)]
    return {
        "n": error.size,
        "median_log_error": np.median(error),
        "log_error_ci_lo": np.percentile(boot, 2.5),
        "log_error_ci_hi": np.percentile(boot, 97.5),
        "log_error_p25": np.percentile(error, 25),
        "log_error_p75": np.percentile(error, 75),
        "median_signed_log_ratio": np.median(signed),
        "typical_fold_error": 10 ** np.median(error),
        "frac_within_2x": (error <= np.log10(2)).mean(),
        "frac_within_3x": (error <= np.log10(3)).mean(),
        "frac_below_target": (signed < 0).mean(),
    }


def relative_error_tables(ensemble: pd.DataFrame, targets: pd.DataFrame, out: Path, n_boot: int) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    data = ensemble.assign(target_force_rms=ensemble.campaign.map(CAMPAIGNS))
    classes = targets.set_index("target_force_rms").distribution_class
    in_dist = data[data.target_force_rms.map(classes) == "in-distribution"]
    unseen = [s for s in SYSTEMS if s in set(COVERAGE[COVERAGE.n_structures == 0].system)]

    rows = []
    for subset, sel in (("all", data), ("exact_only", data[data.chemical_outcome == "exact"])):
        for target, group in sel.groupby("target_force_rms"):
            for system_id, g in [("ALL", group), *group.groupby("system_id")]:
                rows.append({"subset": subset, "target_force_rms": target, "distribution_class": classes[target], "system_id": system_id}
                            | log_error_row(g.force_rms.to_numpy(), g.target_force_rms.to_numpy(), n_boot, rng))
        pooled = in_dist[in_dist.sample_id.isin(sel.sample_id)]
        for system_id, g in (("ALL", pooled), ("ALL_OMAT24_CHEMISTRY", pooled[~pooled.system_id.isin(unseen)])):
            rows.append({"subset": subset, "target_force_rms": np.nan, "distribution_class": "in-distribution", "system_id": system_id}
                        | log_error_row(g.force_rms.to_numpy(), g.target_force_rms.to_numpy(), n_boot, rng))
    errors = pd.DataFrame(rows)
    errors.to_csv(out / "force_log_error.csv", index=False)

    # Seeds are matched across campaigns, so every comparison below is paired by (system, sample index).
    reference = pd.read_csv(E2_ANALYSIS / "mlip_ensemble_force_rms.csv")
    reference = reference[reference.campaign.isin(REFERENCES)]
    paired = pd.concat([ensemble, reference], ignore_index=True)
    paired["index"] = paired.sample_id.str.extract(r"(\d+)$", expand=False).astype(int)
    paired = paired.pivot(index=["system_id", "index"], columns="campaign", values="force_rms")
    if paired.isna().any().any():
        raise RuntimeError("Campaigns are not matched seed by seed")
    cross = []
    for own, target in CAMPAIGNS.items():
        hit = (np.abs(np.log10(paired / target)) <= np.log10(2)).astype(float)
        for source in [*CAMPAIGNS, *REFERENCES]:
            diff = hit[source] - hit[own]
            half = 1.96 * diff.std() / np.sqrt(len(diff))
            cross.append({"evaluated_target": target, "distribution_class": classes[target], "source_campaign": source,
                          "source_target": CAMPAIGNS.get(source, np.nan), "frac_within_2x": hit[source].mean(),
                          "diff_vs_own_target": diff.mean(), "diff_ci_lo": diff.mean() - half, "diff_ci_hi": diff.mean() + half})
    pd.DataFrame(cross).to_csv(out / "force_cross_target.csv", index=False)

    seeds = []
    order = list(CAMPAIGNS)
    steps = [*zip(order, order[1:]), (order[0], order[-1]), (order[1], order[-1])]
    for low, high in steps:
        seeds.append({"target_low": CAMPAIGNS[low], "target_high": CAMPAIGNS[high],
                      "frac_seeds_force_increases": (paired[high] > paired[low]).mean()})
    pd.DataFrame(seeds).to_csv(out / "force_seed_paired.csv", index=False)
    return errors


def bootstrap_median_ratio(a: np.ndarray, b: np.ndarray, n_boot: int, rng) -> tuple[float, float]:
    ratios = [
        np.median(rng.choice(a, a.size)) / np.median(rng.choice(b, b.size))
        for _ in range(n_boot)
    ]
    return tuple(float(x) for x in np.percentile(ratios, [2.5, 97.5]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlip-root", type=Path, default=E3_ROOT / "results" / "mlip")
    parser.add_argument("--out", type=Path, default=E3_ROOT / "analysis")
    parser.add_argument("--models", default=",".join(sorted(configured_models())))
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    models = set(args.models.split(","))
    if not models <= configured_models():
        raise RuntimeError(f"Unknown models: {sorted(models - configured_models())}")

    data = load_mlip(args.mlip_root)
    data = data[data.model.isin(models)]
    manifests = [
        E3_ROOT / "analysis" / "sample_manifest_force_010_050.csv",
        E3_ROOT / "analysis" / "sample_manifest_force_100_200.csv",
    ]
    expected = expected_ids(manifests)
    validate_coverage(data, expected, models)

    finite = pd.to_numeric(data.finite, errors="coerce").fillna(0).astype(bool)
    ok = data[(data.status == "ok") & finite].copy()
    status = ok.groupby(["model", "campaign"]).status.value_counts().unstack(fill_value=0)
    all_status = data.groupby(["model", "campaign"]).status.value_counts().unstack(fill_value=0)
    all_status.to_csv(args.out / "mlip_status.csv")

    ensemble = (
        ok.groupby(["sample_id", "campaign", "system_id", "chemical_outcome"])
        .force_rms.median()
        .reset_index()
        .assign(model="ensemble-median")
    )
    baseline = pd.read_csv(E2_ANALYSIS / "mlip_ensemble_force_rms.csv")
    baseline = baseline[baseline.campaign == "C3low_chemforcegen_nomask"].copy()
    e3_ensemble = ensemble.copy()
    ensemble = pd.concat([baseline, e3_ensemble], ignore_index=True)
    ensemble.to_csv(args.out / "mlip_ensemble_force_rms.csv", index=False)

    exact = ok[ok.chemical_outcome == "exact"]
    all_model_data = pd.concat(
        [ok[["sample_id", "campaign", "system_id", "chemical_outcome", "model", "force_rms"]], e3_ensemble]
    )
    exact_ensemble = e3_ensemble[e3_ensemble.chemical_outcome == "exact"]
    rows = add_aggregate_rows(all_model_data, "all")
    rows += add_aggregate_rows(
        pd.concat([exact[["sample_id", "campaign", "system_id", "chemical_outcome", "model", "force_rms"]], exact_ensemble]),
        "exact_only",
    )
    summary = pd.DataFrame(rows)

    baseline_summary = pd.read_csv(E2_ANALYSIS / "force_rms_by_model_campaign_system.csv")
    baseline_summary = baseline_summary[
        (baseline_summary.campaign == "C3low_chemforcegen_nomask")
        & baseline_summary.model.isin(models | {"ensemble-median"})
    ]
    baseline_summary = baseline_summary[summary.columns]
    summary = pd.concat([baseline_summary, summary], ignore_index=True)
    summary.to_csv(args.out / "force_rms_by_model_campaign_system.csv", index=False)

    response = summary[
        (summary.model == "ensemble-median")
        & (summary.subset == "all")
        & summary.campaign.isin(CAMPAIGNS)
    ].copy()
    response["target_force_rms"] = response.campaign.map(CAMPAIGNS)
    targets = classify_targets()
    targets.to_csv(args.out / "target_distribution.csv", index=False)
    response["distribution_class"] = response.campaign.map(targets.set_index("campaign").distribution_class)
    response.sort_values(["system_id", "target_force_rms"]).to_csv(
        args.out / "force_response.csv", index=False
    )

    errors = relative_error_tables(ensemble, targets, args.out, args.n_boot)

    fidelity = []
    for tag in ("force_010_050", "force_100_200"):
        path = args.out / f"summary_by_campaign_system_{tag}.csv"
        if path.exists():
            fidelity.append(pd.read_csv(path))
    if fidelity:
        fidelity_df = pd.concat(fidelity, ignore_index=True)
        fidelity_df["target_force_rms"] = fidelity_df.campaign.map(CAMPAIGNS)
        fidelity_df.sort_values(["target_force_rms", "campaign", "system_id"]).to_csv(
            args.out / "chemical_fidelity_by_force.csv", index=False
        )

    rng = np.random.default_rng(0)
    ordered = list(CAMPAIGNS)
    comparisons = []
    for subset, selected in (("all", ensemble), ("exact_only", ensemble[ensemble.chemical_outcome == "exact"])):
        for left, right in zip(ordered, ordered[1:]):
            a = selected[selected.campaign == left].force_rms.to_numpy()
            b = selected[selected.campaign == right].force_rms.to_numpy()
            ratio_lo, ratio_hi = bootstrap_median_ratio(b, a, args.n_boot, rng)
            comparisons.append(
                {
                    "subset": subset,
                    "a": left,
                    "b": right,
                    "target_a": CAMPAIGNS[left],
                    "target_b": CAMPAIGNS[right],
                    "median_a": float(np.median(a)),
                    "median_b": float(np.median(b)),
                    "median_ratio_b_over_a": float(np.median(b) / np.median(a)),
                    "ratio_ci_lo": ratio_lo,
                    "ratio_ci_hi": ratio_hi,
                    "mwu_p": float(mannwhitneyu(a, b).pvalue),
                }
            )
    pd.DataFrame(comparisons).to_csv(args.out / "force_response_comparisons.csv", index=False)

    print(errors[(errors.subset == "all") & errors.system_id.str.startswith("ALL")].round(3).to_string(index=False))
    print(
        response[response.system_id == "ALL"][
            ["target_force_rms", "distribution_class", "median", "p25", "p75", "frac_le_0.5", "frac_le_1.0"]
        ].to_string(index=False)
    )
    print(all_status.to_string())


if __name__ == "__main__":
    main()
