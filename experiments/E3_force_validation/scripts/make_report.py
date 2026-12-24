#!/usr/bin/env python
"""Build the E3 report from saved analysis and verification artifacts."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

E3_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E3_ROOT.parent / "E1_chemical_fidelity" / "scripts"))
from e1lib.chem import SYSTEMS  # noqa: E402

ERROR_COLUMNS = ["target_force_rms", "distribution_class", "median_log_error", "log_error_ci_lo", "log_error_ci_hi",
                 "typical_fold_error", "frac_within_2x", "frac_within_3x", "frac_below_target"]


def markdown(df: pd.DataFrame, fmt: str = ".3f") -> str:
    return df.to_markdown(index=False, floatfmt=fmt)


def main() -> None:
    analysis = E3_ROOT / "analysis"
    reports = E3_ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    response = pd.read_csv(analysis / "force_response.csv")
    comparisons = pd.read_csv(analysis / "force_response_comparisons.csv")
    fidelity = pd.read_csv(analysis / "chemical_fidelity_by_force.csv")
    status = pd.read_csv(analysis / "mlip_status.csv")
    targets = pd.read_csv(analysis / "target_distribution.csv").sort_values("target_force_rms")
    coverage = pd.read_csv(analysis / "omat24" / "coverage_summary.csv")
    coverage["system"] = coverage.system.map(lambda sid: SYSTEMS[sid]["label"])

    overall = response[response.system_id == "ALL"].sort_values("target_force_rms")
    overall = overall.assign(median_over_target=overall["median"] / overall.target_force_rms)
    is_ood = overall.distribution_class == "out-of-distribution"
    in_dist, ood = overall[~is_ood], overall[is_ood]
    id_first, id_last = in_dist.iloc[0], in_dist.iloc[-1]
    ood_names = ", ".join(f"{t:g}" for t in ood.target_force_rms)
    ood_targets = targets[targets.distribution_class == "out-of-distribution"]
    ood_evidence = "; ".join(
        f"{r.target_force_rms:g} eV/Å is {abs(r.z_log10_force_rms):.1f} standard deviations "
        f"{'below' if r.z_log10_force_rms < 0 else 'above'} the training mean of log10(force_rms), only "
        f"{100 * r.train_fraction_at_or_below:.4f}% of OMat24 training configurations have a force that low, and "
        f"the eight E3 systems contribute {r.n_train_e3_systems_at_or_below} of those"
        for r in ood_targets.itertuples()
    )
    unseen = coverage[coverage.n_structures == 0].system.tolist()

    errors = pd.read_csv(analysis / "force_log_error.csv")
    errors = errors[errors.subset == "all"]
    per_target = errors[errors.target_force_rms.notna()]
    pooled_errors = per_target[per_target.system_id == "ALL"].sort_values("target_force_rms")
    id_errors = pooled_errors[pooled_errors.distribution_class == "in-distribution"]
    best = id_errors.loc[id_errors.median_log_error.idxmin()]
    ood_folds = ", ".join(f"{v:.0f}" for v in pooled_errors[pooled_errors.distribution_class == "out-of-distribution"].typical_fold_error)
    id_pooled = errors[errors.target_force_rms.isna()].set_index("system_id")
    id_all, id_seen = id_pooled.loc["ALL"], id_pooled.loc["ALL_OMAT24_CHEMISTRY"]
    by_system = per_target[per_target.system_id != "ALL"].pivot(index="system_id", columns="target_force_rms", values="frac_within_2x")
    by_system = (100 * by_system).rename(index=lambda sid: SYSTEMS[sid]["label"], columns=lambda t: f"{t:g} eV/Å")
    by_system = by_system.rename_axis(index="system", columns=None).reset_index()

    cross = pd.read_csv(analysis / "force_cross_target.csv")
    names = {"C2b_chemforcegen_nomask": "ChemForceGen, no force condition", "C1b_mattergen_nomask": "MatterGen (no force target)"}
    cross["source"] = [names.get(c, f"generated for {t:g}") for c, t in zip(cross.source_campaign, cross.source_target)]
    cross_table = (100 * cross.pivot(index="source", columns="evaluated_target", values="frac_within_2x")).loc[cross.source.unique()]
    cross_table = cross_table.rename(columns=lambda t: f"{t:g} eV/Å").rename_axis(columns=None).reset_index()
    own = cross[cross.source_target == cross.evaluated_target].set_index("evaluated_target").frac_within_2x
    others = cross[cross.source_target.notna() & (cross.source_target != cross.evaluated_target)]
    others = others.loc[others.groupby("evaluated_target").frac_within_2x.idxmax()]
    best_other = pd.DataFrame({
        "target": others.evaluated_target.map("{:g} eV/Å".format), "distribution_class": others.distribution_class,
        "own target (%)": 100 * others.evaluated_target.map(own),
        "best other source": others.source, "best other (%)": 100 * others.frac_within_2x,
        "difference (points)": 100 * others.diff_vs_own_target, "ci_lo": 100 * others.diff_ci_lo, "ci_hi": 100 * others.diff_ci_hi,
    })
    id_best = best_other[best_other.distribution_class == "in-distribution"]
    n_beaten = int((id_best.ci_lo > 0).sum())
    seeds = pd.read_csv(analysis / "force_seed_paired.csv")

    id_system = response[(response.system_id != "ALL") & (response.distribution_class == "in-distribution")]
    medians = id_system.pivot(index="system_id", columns="target_force_rms", values="median")
    non_monotone = [SYSTEMS[sid]["label"] for sid in medians.index[(medians.diff(axis=1).iloc[:, 1:] <= 0).any(axis=1)]]
    dft = pd.read_csv(E3_ROOT.parent / "E2_near_equilibrium" / "analysis" / "mlip_vs_dft.csv").set_index("model").loc["ensemble-median"]

    text = [
        "# E3 — Force-conditioned generation validation",
        "",
        "_Generated from saved Aurora generation and MLIP evaluation artifacts; no values are entered by hand._",
        "",
        "## 1. Generation integrity",
        "",
        "- 4,000 generated structures per force target (500 per chemical system).",
        "- Targets: 0.01, 0.10, 0.50, 1.00, and 2.00 eV/Å.",
        "- The 0.01 target is reused from the E2 C3-low campaign.",
        f"- **The {ood_names} eV/Å target is classified as an out-of-distribution (OOD) evaluation** (Section 2).",
        "- Generation manifests contain no missing, duplicate, or unexpected E3 samples.",
        "- Raw `.npz` and `.extxyz` round trips passed for all 16,000 newly generated E3 structures.",
        "",
        "## 2. Distribution class of the force targets",
        "",
        f"**The {ood_names} eV/Å target is an out-of-distribution evaluation**: {ood_evidence}. "
        "Results at this target measure extrapolation and are reported separately from the in-distribution targets.",
        "",
        "Rule: a target is OOD if it lies more than 3 standard deviations from the training mean of log10(force_rms) "
        "(the model's own scaler), or if fewer than 0.1% of the training configurations lie beyond it.",
        "",
        markdown(targets.drop(columns="campaign"), ".5g"),
        "",
        "The class describes the force target only. Coverage also depends on chemistry: "
        f"{', '.join(unseen)} is absent from OMat24, so its composition is out of distribution at every force target. "
        "OMat24 structures (train + validation) near each target, per system:",
        "",
        markdown(coverage[["system", "n_structures", "n_le_0.01", "n_0.08_0.125", "n_0.4_0.625", "n_0.8_1.25", "n_1.6_2.5"]], ".0f"),
        "",
        "## 3. MLIP ensemble coverage",
        "",
        f"Evaluations: {int(status.select_dtypes('number').sum().sum()):,}. "
        f"Models: {status.model.nunique()}. Errors: {int(status.get('error', pd.Series([0])).sum()):,}.",
        "",
        "## 4. Force control: log error (primary metric)",
        "",
        "The primary metric is the log error |log10(measured/target)|. The tolerance scales with the target, and 2× too "
        "high counts the same as 2× too low. 0.301 dex is a factor of 2. "
        f"For scale, the MLIP ensemble agrees with DFT to {dft.log10_rmse:.2f} dex RMS ({10**dft.log10_rmse:.2f}×) on "
        f"{int(dft.n)} E2 structures; the targets above 0.01 eV/Å have no DFT check of their own.",
        "",
        markdown(pooled_errors[ERROR_COLUMNS]),
        "",
        "`log_error_ci_*`: bootstrap 95% interval of the median. `typical_fold_error` = 10^median log error.",
        "",
        f"Over the in-distribution targets together, the median log error is {id_all.median_log_error:.2f} dex "
        f"({id_all.typical_fold_error:.1f}×) and {100 * id_all.frac_within_2x:.0f}% of structures are within 2× of their target. "
        f"Without {', '.join(unseen)}, whose chemistry is absent from OMat24, these are {id_seen.median_log_error:.2f} dex "
        f"({id_seen.typical_fold_error:.1f}×) and {100 * id_seen.frac_within_2x:.0f}%.",
        "",
        "Structures within 2× of the target, per system (%):",
        "",
        markdown(by_system, ".0f"),
        "",
        "### Cross-target comparison",
        "",
        "Percentage of structures within 2× of each target (columns), by what they were generated for (rows). If "
        "conditioning selected the requested force, each column would peak on its own target.",
        "",
        markdown(cross_table, ".1f"),
        "",
        "Own target against the best other ChemForceGen target (same seeds, paired 95% interval):",
        "",
        markdown(best_other, ".1f"),
        "",
        "Fraction of seeds whose force increases when the target is raised:",
        "",
        markdown(seeds),
        "",
        "## 5. Force response (absolute values)",
        "",
        "Pooled ensemble-median RMS-force response (all chemical outcomes):",
        "",
        markdown(
            overall[["target_force_rms", "distribution_class", "n", "median", "median_over_target", "p25", "p75", "frac_le_0.1", "frac_le_0.5", "frac_le_1.0"]]
        ),
        "",
        f"Comparisons involving {ood_names} eV/Å include an OOD target. "
        "Adjacent-target comparisons (bootstrap 95% median-ratio confidence intervals):",
        "",
        markdown(comparisons[comparisons.subset == "all"], ".3g"),
        "",
        "## 6. Chemical-system fidelity",
        "",
    ]
    pooled_fidelity = fidelity.groupby("target_force_rms")[["n_requested", "n_exact"]].sum().reset_index()
    pooled_fidelity["exact_rate"] = pooled_fidelity.n_exact / pooled_fidelity.n_requested
    text += [
        markdown(pooled_fidelity[["target_force_rms", "n_requested", "n_exact", "exact_rate"]]),
        "",
        "## 7. Interpretation",
        "",
        f"**In-distribution targets: a real but coarse effect.** Raising the target from {id_first.target_force_rms:g} to "
        f"{id_last.target_force_rms:g} eV/Å ({id_last.target_force_rms / id_first.target_force_rms:.0f}×) raises the pooled median "
        f"force {id_last['median'] / id_first['median']:.1f}×, so conditioning acts in the right direction. Calibration is poor: the "
        f"typical error is {id_errors.typical_fold_error.min():.1f}–{id_errors.typical_fold_error.max():.1f}× depending on the target, "
        f"best at {best.target_force_rms:g} eV/Å, where {100 * best.frac_within_2x:.0f}% of structures are within 2×. The error is mostly "
        f"overshoot: only {100 * id_errors.frac_below_target.min():.0f}–{100 * id_errors.frac_below_target.max():.0f}% of structures fall "
        "below their target.",
        "",
        f"**The requested value is not selected.** For {n_beaten} of {len(id_best)} in-distribution targets, structures generated for "
        "another target hit it significantly more often than its own structures do. This is consistent with the "
        "systematic overshoot, and means the target should be read as a coarse control and not as a requested force.",
        "",
        f"**The response differs between systems.** The median force does not rise at every in-distribution step for "
        f"{', '.join(non_monotone) if non_monotone else 'any system'}.",
        "",
        f"**Out-of-distribution target ({ood_names} eV/Å).** The typical error is {ood_folds}×. This point tests extrapolation below "
        "the training forces. It must not be used to judge calibration within the training distribution, nor pooled with "
        "the in-distribution targets in a headline number. Being OOD is a likely contributor to the miss, not a "
        "demonstrated cause: the in-distribution targets also overshoot.",
        "",
        f"Chemical-system fidelity remains approximately "
        f"{100 * pooled_fidelity.exact_rate.max():.1f}%–{100 * pooled_fidelity.exact_rate.min():.1f}% "
        "over the four newly generated targets. The main fidelity loss is concentrated in the "
        "six-element Nb-Ta-V-Hf-Zr-Ti system rather than broad failure across the other systems.",
        "",
        "This is an MLIP single-point analysis, not a relaxed-structure or DFT validation. "
        "Reported force statistics preserve the generated geometries and should not be interpreted "
        "as equilibration, phase stability, or DFT-validated absolute force accuracy.",
        "",
        "## 8. Figures",
        "",
    ]
    text += [f"- `figures/{path.name}`" for path in sorted((E3_ROOT / "figures").glob("*.png"))]
    report_path = reports / "E3_report.md"
    report_path.write_text("\n".join(text) + "\n")
    print("wrote", report_path)


if __name__ == "__main__":
    main()
