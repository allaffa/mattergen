#!/usr/bin/env python
"""E2 figures from analysis/ (PDF + 300 dpi PNG)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

E2_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E2_ROOT.parent / "E1_chemical_fidelity" / "scripts"))
from e1lib.chem import SYSTEMS  # noqa: E402

CAMPS = [("C1b_mattergen_nomask", "C1 MatterGen", "#4C72B0"), ("C2b_chemforcegen_nomask", "C2 ChemForceGen (no force)", "#DD8452"),
         ("C3low_chemforcegen_nomask", "C3-low ChemForceGen (0.01 eV/Å)", "#55A868")]


def save(fig, name):
    d = E2_ROOT / "figures"
    d.mkdir(exist_ok=True)
    fig.savefig(d / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(d / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    an = E2_ROOT / "analysis"
    ens = pd.read_csv(an / "mlip_ensemble_force_rms.csv")
    f = ens.force_rms.clip(1e-3)
    bins = np.logspace(-3, np.ceil(np.log10(f.max()) * 10) / 10 + 0.1, 61)
    assert ((f >= bins[0]) & (f <= bins[-1])).all()

    fig, ax = plt.subplots(figsize=(6, 3.6))
    for c, lab, col in CAMPS:
        v = ens[ens.campaign == c].force_rms.clip(1e-3)
        ax.hist(v, bins=bins, histtype="step", lw=1.6, color=col, label=f"{lab} (median {np.median(v):.2f})")
    ax.axvline(0.01, color="k", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("RMS atomic force, ensemble median of 20 MLIPs (eV/Å)")
    ax.set_ylabel("configurations")
    ax.legend(fontsize=7, frameon=False)
    save(fig, "E2-A_force_rms_distribution")

    fig, axs = plt.subplots(2, 4, figsize=(11, 4.8), sharex=True)
    for ax, sid in zip(axs.flat, SYSTEMS):
        for c, lab, col in CAMPS:
            v = ens[(ens.campaign == c) & (ens.system_id == sid)].force_rms.clip(1e-3)
            ax.hist(v, bins=bins, histtype="step", lw=1.3, color=col, label=lab)
        ax.set_xscale("log")
        ax.set_title(SYSTEMS[sid]["label"].replace("-", "–"), fontsize=9)
        ax.axvline(0.01, color="k", ls=":", lw=0.8)
    axs[0, 0].legend(fontsize=6, frameon=False)
    fig.supxlabel("RMS atomic force, ensemble median (eV/Å)")
    fig.tight_layout()
    save(fig, "E2-B_force_rms_by_system")

    d = pd.read_csv(an / "force_rms_by_model_campaign_system.csv")
    d = d[(d.system_id == "ALL") & (d.subset == "all")]
    p = d.pivot(index="model", columns="campaign", values="median").sort_values("C1b_mattergen_nomask")
    fig, ax = plt.subplots(figsize=(6, 5.2))
    y = np.arange(len(p))
    for c, lab, col in CAMPS:
        ax.scatter(p[c], y, color=col, label=lab, s=18)
    ax.set_yticks(y, p.index, fontsize=7)
    ax.set_xscale("log")
    ax.set_xlabel("median RMS atomic force over 4,000 configurations (eV/Å)")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    save(fig, "E2-C_force_rms_per_mlip")

    g = an / "geometry_descriptors.csv"
    if g.exists():
        g = pd.read_csv(g)
        fig, ax = plt.subplots(figsize=(6, 3.4))
        b = np.linspace(0, 4, 81)
        for c, lab, col in CAMPS:
            ax.hist(g[g.campaign == c].dmin, bins=b, histtype="step", lw=1.5, color=col, label=lab)
        ax.set_xlabel("shortest interatomic distance (Å)")
        ax.set_ylabel("configurations")
        ax.legend(fontsize=7, frameon=False)
        save(fig, "E2-D_min_distance")

    dft = an / "mlip_vs_dft_pairs.csv"
    if dft.exists():
        j = pd.read_csv(dft)
        e = j[j.model == "ensemble-median"]
        fig, ax = plt.subplots(figsize=(4.2, 4))
        for c, lab, col in CAMPS:
            x = e[e.campaign == c]
            ax.scatter(x.dft_force_rms, x.force_rms, s=10, color=col, label=lab, alpha=0.8)
        lim = [1e-2, max(1e3, e[["dft_force_rms", "force_rms"]].max().max())]
        ax.plot(lim, lim, "k--", lw=0.8)
        ax.set_xscale("log"), ax.set_yscale("log")
        ax.set_xlabel("DFT (VASP PBE) RMS force (eV/Å)")
        ax.set_ylabel("MLIP ensemble-median RMS force (eV/Å)")
        ax.legend(fontsize=6, frameon=False)
        save(fig, "E2-E_mlip_vs_dft")
    print("figures written to", E2_ROOT / "figures")


if __name__ == "__main__":
    main()
