#!/usr/bin/env python
"""Generate E3 force-response figures from aggregated Aurora MLIP results."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

E3_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = E3_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT / "experiments" / "E1_chemical_fidelity" / "scripts"))
from e1lib.chem import SYSTEMS

CAMPAIGN_ORDER = [
    "C3low_chemforcegen_nomask",
    "C3f010_chemforcegen_nomask",
    "C3f050_chemforcegen_nomask",
    "C3f100_chemforcegen_nomask",
    "C3f200_chemforcegen_nomask",
]
COLORS = ["#4C72B0", "#55A868", "#CCB974", "#DD8452", "#C44E52"]


def save(fig, name: str) -> None:
    output = E3_ROOT / "figures"
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(output / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def heatmap(ax, values, columns, rows) -> None:
    ax.imshow(values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for (i, j), v in np.ndenumerate(values):
        ax.text(j, i, f"{v:.0f}" if v >= 0.95 or v == 0 else f"{v:.1f}", ha="center", va="center", fontsize=8, color="white" if v > 60 else "black")
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(rows)), rows, fontsize=8)


def mark_ood(ax, rows, size: float) -> None:
    """Hollow marker for targets classified as out-of-distribution."""
    ood = rows[rows.distribution_class == "out-of-distribution"]
    ax.plot(ood.target_force_rms, ood["median"], "o", ms=size, mfc="white", mec="#C44E52", mew=1.5, zorder=5,
            label="out-of-distribution target")


def main() -> None:
    analysis = E3_ROOT / "analysis"
    response = pd.read_csv(analysis / "force_response.csv")
    ensemble = pd.read_csv(analysis / "mlip_ensemble_force_rms.csv")

    overall = response[response.system_id == "ALL"]
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(overall.target_force_rms, overall["median"], "o-", label="ensemble median")
    mark_ood(ax, overall, 7)
    ax.fill_between(
        overall.target_force_rms,
        overall.p25,
        overall.p75,
        alpha=0.2,
        label="interquartile range",
    )
    limits = [0.008, 3.0]
    ax.plot(limits, limits, "k--", lw=0.8, label="target")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Conditioned target RMS force (eV/Å)")
    ax.set_ylabel("Measured RMS force, MLIP ensemble median (eV/Å)")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "E3-A_force_response")

    fig, axs = plt.subplots(2, 4, figsize=(11, 5), sharex=True, sharey=True)
    for ax, system_id in zip(axs.flat, SYSTEMS):
        rows = response[response.system_id == system_id]
        ax.plot(rows.target_force_rms, rows["median"], "o-", ms=3)
        mark_ood(ax, rows, 5)
        ax.plot(limits, limits, "k--", lw=0.6)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(SYSTEMS[system_id]["label"].replace("-", "–"), fontsize=9)
    axs.flat[0].legend(frameon=False, fontsize=6)
    fig.supxlabel("Conditioned target RMS force (eV/Å)")
    fig.supylabel("Measured ensemble-median RMS force (eV/Å)")
    fig.tight_layout()
    save(fig, "E3-B_force_response_by_system")

    clipped = ensemble.force_rms.clip(1e-3)
    bins = np.logspace(-3, np.ceil(np.log10(clipped.max()) * 10) / 10 + 0.1, 61)
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for campaign, color in zip(CAMPAIGN_ORDER, COLORS):
        row = overall[overall.campaign == campaign].iloc[0]
        target = row.target_force_rms
        tag = ", OOD target" if row.distribution_class == "out-of-distribution" else ""
        values = ensemble[ensemble.campaign == campaign].force_rms.clip(1e-3)
        ax.hist(
            values,
            bins=bins,
            histtype="step",
            lw=1.5,
            color=color,
            label=f"{target:g} eV/Å{tag} (median {np.median(values):.2f})",
        )
    ax.set_xscale("log")
    ax.set_xlabel("RMS atomic force, ensemble median (eV/Å)")
    ax.set_ylabel("configurations")
    ax.legend(frameon=False, fontsize=7)
    save(fig, "E3-C_force_distributions")

    summary = pd.read_csv(analysis / "force_rms_by_model_campaign_system.csv")
    summary = summary[
        (summary.system_id == "ALL")
        & (summary.subset == "all")
        & (summary.model != "ensemble-median")
    ]
    order = sorted(summary.model.unique())
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for i, (campaign, color) in enumerate(zip(CAMPAIGN_ORDER, COLORS)):
        rows = summary[summary.campaign == campaign].set_index("model").reindex(order)
        ax.scatter(rows["median"], np.arange(len(order)) + i * 0.08, color=color, s=15, label=campaign)
    ax.set_yticks(np.arange(len(order)) + 0.16, order, fontsize=7)
    ax.set_xscale("log")
    ax.set_xlabel("Pooled median RMS force across 4,000 structures (eV/Å)")
    ax.legend(frameon=False, fontsize=6, loc="upper right")
    save(fig, "E3-D_force_per_mlip")

    fidelity = pd.read_csv(analysis / "chemical_fidelity_by_force.csv")
    pooled = fidelity.groupby("target_force_rms")[["n_requested", "n_exact"]].sum().reset_index()
    pooled["exact_rate"] = pooled.n_exact / pooled.n_requested
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(pooled.target_force_rms, 100 * pooled.exact_rate, "o-")
    ax.set_xscale("log")
    ax.set_xlabel("Conditioned target RMS force (eV/Å)")
    ax.set_ylabel("Exact requested chemical system (%)")
    save(fig, "E3-E_chemical_fidelity")

    errors = pd.read_csv(analysis / "force_log_error.csv")
    errors = errors[(errors.subset == "all") & errors.target_force_rms.notna()]
    pooled = errors[errors.system_id == "ALL"].sort_values("target_force_rms").reset_index(drop=True)
    labels = [f"{t:g}" + ("\n(OOD)" if c == "out-of-distribution" else "") for t, c in zip(pooled.target_force_rms, pooled.distribution_class)]
    colors = ["#C44E52" if c == "out-of-distribution" else "#4C72B0" for c in pooled.distribution_class]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4), width_ratios=[1, 1.35])
    x = np.arange(len(pooled))
    left.bar(x, pooled.median_log_error, color=colors, alpha=0.8)
    left.vlines(x, pooled.log_error_p25, pooled.log_error_p75, color="k", lw=1)
    left.axhline(np.log10(2), color="k", ls="--", lw=0.8)
    left.text(len(x) - 0.45, np.log10(2) + 0.03, "2×", ha="right", fontsize=8)
    for i, row in pooled.iterrows():
        left.text(i + 0.06, row.median_log_error + 0.03, f"{row.typical_fold_error:.1f}×", fontsize=8)
    left.set_xticks(x, labels)
    left.set_xlabel("Target RMS force (eV/Å)")
    left.set_ylabel("|log10(measured / target)| (dex)")
    left.set_title("Median log error (line: interquartile range)", fontsize=9)
    grid = errors[errors.system_id != "ALL"].pivot(index="system_id", columns="target_force_rms", values="frac_within_2x")
    heatmap(right, 100 * grid.to_numpy(), labels, [SYSTEMS[s]["label"].replace("-", "–") for s in grid.index])
    right.set_xlabel("Target RMS force (eV/Å)")
    right.set_title("Structures within 2× of the target (%)", fontsize=9)
    fig.tight_layout()
    save(fig, "E3-F_log_error")

    cross = pd.read_csv(analysis / "force_cross_target.csv")
    grid = cross.pivot(index="source_campaign", columns="evaluated_target", values="frac_within_2x")
    grid = grid.loc[[*CAMPAIGN_ORDER, "C2b_chemforcegen_nomask", "C1b_mattergen_nomask"]]
    rows = [f"generated for {t:g}" for t in pooled.target_force_rms] + ["ChemForceGen, no force", "MatterGen"]
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    heatmap(ax, 100 * grid.to_numpy(), labels, rows)
    for i in range(len(pooled)):
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec="#C44E52", lw=2))
    ax.set_xlabel("Target the structures are scored against (eV/Å)")
    ax.set_title("Structures within 2× of the target (%); boxes: own target", fontsize=9)
    save(fig, "E3-G_cross_target")

    sweep_path = analysis / "guidance_sweep.csv"
    if sweep_path.exists():
        sweep = pd.read_csv(sweep_path)
        fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 3.8), sharex=True)
        for (target, rows), color in zip(sweep[sweep.target_force_rms != "all"].groupby("target_force_rms"), COLORS[1:]):
            left.plot(rows.guidance_scale, 100 * rows.frac_within_2x, "o-", color=color, ms=4, label=f"target {float(target):g} eV/Å")
        pooled = sweep[sweep.target_force_rms == "all"]
        left.plot(pooled.guidance_scale, 100 * pooled.frac_within_2x, "k--", lw=1.5, label="all targets")
        right.plot(pooled.guidance_scale, 100 * pooled.frac_exact_chemistry, "o-", color="#4C72B0", ms=4)
        for ax, title in ((left, "Structures within 2× of the target (%)"), (right, "Exact requested chemistry (%)")):
            ax.axvline(2.0, color="grey", ls=":", lw=1)
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("Guidance scale (dotted: value used in E1–E3)")
            ax.set_ylim(0, None)
        left.set_ylim(0, 65)
        left.legend(frameon=False, fontsize=7, ncol=2, loc="upper right")
        fig.tight_layout()
        save(fig, "E3-H_guidance_scale")

    print("figures written to", E3_ROOT / "figures")


if __name__ == "__main__":
    main()
