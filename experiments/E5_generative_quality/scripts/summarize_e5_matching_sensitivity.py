#!/usr/bin/env python
"""Aggregate all six completed E5 matching settings into manuscript deliverables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "matching_sensitivity"
DEFAULT_OUTPUT = DEFAULT_INPUT / "manuscript"


def _completed_runs(input_root: Path) -> list[Path]:
    runs = []
    for status_path in sorted(input_root.glob("scale_*_*/status.json")):
        status = json.loads(status_path.read_text())
        if status.get("state") == "complete" and not status.get("pilot"):
            runs.append(status_path.parent)
    settings = {(json.loads((path / "status.json").read_text())["scale"], json.loads((path / "status.json").read_text())["tolerance"]) for path in runs}
    expected = {(scale, tolerance) for scale in (True, False) for tolerance in ("tight", "default", "loose")}
    if settings != expected or len(runs) != len(expected):
        raise RuntimeError(
            f"expected exactly six complete runs with distinct settings, found {len(runs)} runs and settings {sorted(settings)}"
        )
    return runs


def _read_runs(runs: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summaries, matching, novelty, baselines = [], [], [], []
    for run in runs:
        status = json.loads((run / "status.json").read_text())
        scale, tolerance = status["scale"], status["tolerance"]
        s = pd.read_csv(run / "campaign_summary.csv")
        m = pd.read_csv(run / "matching_groups.csv")
        n = pd.read_csv(run / "novelty_groups.csv")
        b = pd.read_csv(run / "baseline_reproduction.csv") if scale else pd.DataFrame()
        for frame in (s, m, n, b):
            frame["scale"] = scale
            frame["tolerance"] = tolerance
        summaries.append(s); matching.append(m); novelty.append(n); baselines.append(b)
    return pd.concat(summaries), pd.concat(matching), pd.concat(novelty), pd.concat(baselines, ignore_index=True)


def _campaign_aggregate(summaries: pd.DataFrame) -> pd.DataFrame:
    group = summaries.groupby(["campaign", "scale", "tolerance", "force_target"], dropna=False).agg(
        valid=("valid", "sum"), distinct=("distinct", "sum"), duplicates=("duplicates", "sum"),
        singleton_groups=("singleton_groups", "sum"), queries=("queries", "sum"), searched=("searched", "sum"),
        matched=("matched", "sum"), unmatched=("unmatched", "sum"), unsearchable=("unsearchable", "sum"),
        runtime_seconds=("runtime_seconds", "sum"), novelty_runtime_seconds=("novelty_runtime_seconds", "sum"),
        pair_comparisons=("pair_comparisons", "sum"), novelty_pair_comparisons=("novelty_pair_comparisons", "sum"),
    ).reset_index()
    requested = {
        "C1b_mattergen_nomask": 4000, "C2b_chemforcegen_nomask": 4000,
        "C3low_chemforcegen_nomask": 4000, "C3f010_chemforcegen_nomask": 4000,
        "C3f050_chemforcegen_nomask": 4000, "C3f100_chemforcegen_nomask": 4000,
        "C3f200_chemforcegen_nomask": 4000, "C4f001_force_only": 500,
        "C4f010_force_only": 500, "C4f050_force_only": 500,
        "C4f100_force_only": 500, "C4f200_force_only": 500,
    }
    group["requested"] = group["campaign"].map(requested)
    group["uniqueness"] = group["distinct"] / group["valid"]
    group["coverage"] = group["searched"] / group["queries"]
    group["novelty"] = 1 - group["matched"] / group["searched"]
    group.loc[group["searched"] == 0, "novelty"] = np.nan
    return group


def _plots(summary: pd.DataFrame, output: Path) -> None:
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper")
    order = ["tight", "default", "loose"]

    for campaign in ("C1b_mattergen_nomask", "C2b_chemforcegen_nomask"):
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        g = summary[summary.campaign == campaign]
        sns.barplot(g, x="tolerance", y="uniqueness", hue="scale", order=order, ax=ax)
        ax.set(title=campaign, xlabel="StructureMatcher tolerance", ylabel="sample-weighted uniqueness")
        ax.set_ylim(0, 1)
        fig.tight_layout()
        for suffix in ("pdf", "png"):
            fig.savefig(figures / f"E5_{campaign}_uniqueness.{suffix}", dpi=300)
        plt.close(fig)

    c3 = summary[summary.campaign.str.startswith("C3")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, scale in zip(axes, (True, False)):
        sns.lineplot(c3[c3.scale == scale], x="force_target", y="uniqueness", hue="tolerance", hue_order=order, marker="o", ax=ax)
        ax.set(title=f"C3 uniqueness, scale={scale}", xlabel="force target (eV/Å)", ylabel="sample-weighted uniqueness" if scale else "")
        ax.set_xscale("log"); ax.set_ylim(0, 1)
    fig.tight_layout()
    for suffix in ("pdf", "png"):
        fig.savefig(figures / f"E5_C3_uniqueness_sensitivity.{suffix}", dpi=300)
    plt.close(fig)

    c4 = summary[summary.campaign.str.startswith("C4")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, scale in zip(axes, (True, False)):
        sns.lineplot(c4[c4.scale == scale], x="force_target", y="uniqueness", hue="tolerance", hue_order=order, marker="o", ax=ax)
        ax.set(title=f"C4 force-only, scale={scale}", xlabel="force target (eV/Å)", ylabel="sample-weighted uniqueness" if scale else "")
        ax.set_xscale("log"); ax.set_ylim(0, 1)
    fig.tight_layout()
    for suffix in ("pdf", "png"):
        fig.savefig(figures / f"E5_C4_uniqueness_sensitivity.{suffix}", dpi=300)
    plt.close(fig)

    novelty = summary[summary.campaign.str.startswith("C2") | summary.campaign.str.startswith("C3")].copy()
    novelty["plot_force_target"] = novelty["force_target"].fillna(0.0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, scale in zip(axes, (True, False)):
        sns.lineplot(novelty[novelty.scale == scale], x="plot_force_target", y="novelty", hue="tolerance", hue_order=order, style="campaign", marker="o", ax=ax)
        ax.set(title=f"C1-relative novelty, scale={scale}", xlabel="force target (eV/Å); C2 at 0", ylabel="novelty" if scale else "")
        ax.set_ylim(0, 1)
    fig.tight_layout()
    for suffix in ("pdf", "png"):
        fig.savefig(figures / f"E5_novelty_sensitivity.{suffix}", dpi=300)
    plt.close(fig)


def _report(summary: pd.DataFrame, baselines: pd.DataFrame) -> str:
    default = summary[summary.tolerance == "default"].pivot(index="campaign", columns="scale", values="uniqueness")
    default["scale_false_minus_true_pct"] = 100 * (default[False] - default[True])
    lines = [
        "# E5 geometric matching sensitivity",
        "",
        "All values use exhaustive, ordered StructureMatcher comparisons within original formula and original atom-count groups. "
        "They describe finite-tolerance geometric matching, not an exact uniqueness definition.",
        "",
        "## Volume normalization",
        "",
        default.reset_index().to_markdown(index=False),
        "",
        "## Interpretation",
        "",
        "Scale=False preserves volume differences in the matcher. A positive scale_false_minus_true_pct means enabling volume "
        "normalization reduces uniqueness by increasing the number of matched structures. A negative value means normalization "
        "increases uniqueness. Robustness is assessed from the six-setting curves, not a single tolerance.",
        "",
        "C3/C4 comparisons are descriptive populations. C4 does not request a chemical population, and its raw near-100% uniqueness "
        "is driven by 2,495 of 2,499 valid samples occupying singleton formula/atom-count groups.",
        "",
        "Novelty is C1-reference novelty only where a compatible formula and original atom count exist. C4 is unassigned where searched=0.",
        "Geometrical similarity does not imply equal force, energy, stability, or training-corpus membership.",
        "",
        "## Baseline reproduction",
        "",
        f"Baseline checks: {int(baselines.passed.sum())}/{len(baselines)} passed.",
        "",
    ]
    failed = baselines[~baselines.passed]
    if len(failed):
        lines.extend(["Unexpected differences:", "", failed.to_markdown(index=False), ""])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    runs = _completed_runs(args.input_root)
    by_system, matching, novelty, baselines = _read_runs(runs)
    summary = _campaign_aggregate(by_system)
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "figures").mkdir(exist_ok=True)
    summary.to_csv(args.output_root / "campaign_summary_all_settings.csv", index=False)
    summary.to_latex(args.output_root / "campaign_summary_all_settings.tex", index=False, float_format="%.4f", escape=True)
    baselines.to_csv(args.output_root / "baseline_reproduction_all_settings.csv", index=False)
    default = summary[summary.tolerance == "default"].pivot(index="campaign", columns="scale", values="uniqueness").reset_index()
    default.to_csv(args.output_root / "default_scale_true_false.csv", index=False)
    default.to_latex(args.output_root / "default_scale_true_false.tex", index=False, float_format="%.4f", escape=True)
    _plots(summary, args.output_root)
    (args.output_root / "scientific_report.md").write_text(_report(summary, baselines))
    (args.output_root / "provenance.json").write_text(json.dumps({"runs": [str(path) for path in runs]}, indent=2) + "\n")
    print(args.output_root)


if __name__ == "__main__":
    main()
