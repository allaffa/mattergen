#!/usr/bin/env python
"""Figures E1-A/B/C generated from the saved sample manifest only (PDF + 300 dpi PNG)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e1lib.chem import SYSTEMS, WORK_ROOT  # noqa: E402
from e1lib.metrics import element_presence, summarize  # noqa: E402

E1_ROOT = Path(__file__).resolve().parents[1]
COLORS = {"a": "#1f77b4", "b": "#d95f02"}
OUTCOME_STYLE = [
    ("n_exact", "Exact match", "#2a9d8f"),
    ("n_missing_only", "Missing elements only", "#e9c46a"),
    ("n_unwanted_only", "Unwanted elements only", "#f4a261"),
    ("n_missing_and_unwanted", "Missing and unwanted", "#e76f51"),
    ("n_unevaluable_or_failed", "Unevaluable / failed", "#8d99ae"),
]

plt.rcParams.update({
    "font.size": 10, "axes.labelsize": 11, "axes.titlesize": 11, "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
})


def save(fig, base: Path):
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_a(s: pd.DataFrame, ca: str, cb: str, na: str, nb: str, out: Path):
    sids = list(SYSTEMS)
    x = np.arange(len(sids))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    for off, camp, key, name in ((-w / 2, ca, "a", na), (w / 2, cb, "b", nb)):
        g = s[s.campaign == camp].set_index("system_id").reindex(sids)
        r = 100 * g.exact_rate.values
        lo, hi = 100 * g.exact_ci_lo.values, 100 * g.exact_ci_hi.values
        ax.bar(x + off, r, w, color=COLORS[key], label=name, edgecolor="black", linewidth=0.5)
        ax.errorbar(x + off, r, yerr=[r - lo, hi - r], fmt="none", ecolor="black", elinewidth=1.0, capsize=2.5)
    ax.set_xticks(x)
    ax.set_xticklabels([SYSTEMS[i]["label"].replace("-", "–") for i in sids], rotation=30, ha="right")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Exact chemical-system fidelity (%)")
    ax.set_xlabel("Requested chemical system")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    save(fig, out)


def fig_b(s: pd.DataFrame, ca: str, cb: str, na: str, nb: str, out: Path):
    sids = list(SYSTEMS)
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    w = 0.38
    x = np.arange(len(sids))
    for off, camp, name, hatch in ((-w / 2, ca, na, None), (w / 2, cb, nb, "//")):
        g = s[s.campaign == camp].set_index("system_id").reindex(sids)
        bottom = np.zeros(len(sids))
        for col, lab, colr in OUTCOME_STYLE:
            v = 100 * g[col].values / g.n_requested.values
            ax.bar(x + off, v, w, bottom=bottom, color=colr, edgecolor="black", linewidth=0.4, hatch=hatch,
                   label=lab if camp == ca else None)
            bottom += v
    ax.set_xticks(x)
    ax.set_xticklabels([SYSTEMS[i]["label"].replace("-", "–") for i in sids], rotation=30, ha="right")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Share of requested configurations (%)")
    ax.set_xlabel(f"Requested chemical system (left bar: {na}; right hatched bar: {nb})")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h, l, frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left")
    save(fig, out)


def fig_c(ep: pd.DataFrame, ca: str, cb: str, na: str, nb: str, out: Path):
    elements = []
    for sid in SYSTEMS:
        for el in SYSTEMS[sid]["elements"]:
            if el not in elements:
                elements.append(el)
    rows = [(sid, camp, name) for sid in SYSTEMS for camp, name in ((ca, na), (cb, nb))]
    M = np.full((len(rows), len(elements)), np.nan)
    for i, (sid, camp, _) in enumerate(rows):
        g = ep[(ep.campaign == camp) & (ep.system_id == sid) & (ep.role == "requested")]
        for _, r in g.iterrows():
            M[i, elements.index(r.element)] = r.frequency
    fig, ax = plt.subplots(figsize=(0.55 * len(elements) + 3.2, 0.32 * len(rows) + 1.6))
    cmap = plt.get_cmap("viridis").copy()
    na_mask = np.isnan(M)
    ax.imshow(np.where(na_mask, 1.0, np.nan), cmap="Greys", vmin=0, vmax=3, alpha=0.5)  # not applicable (grey)
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=0, vmax=1)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if na_mask[i, j]:
                ax.text(j, i, "n/a", ha="center", va="center", color="0.45", fontsize=7)
            else:
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="white" if M[i, j] < 0.6 else "black", fontsize=7)
    ax.set_xticks(range(len(elements)))
    ax.set_xticklabels(elements)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{SYSTEMS[sid]['label'].replace('-', '–')} · {'MG' if camp == ca else 'CFG'}" for sid, camp, _ in rows])
    ax.set_xticks(np.arange(-.5, len(elements), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(rows), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="minor", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("Element")
    cb_ = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb_.set_label("Presence frequency (evaluable configurations)")
    ax.set_title(f"MG = {na}, CFG = {nb}; n/a = element not requested", fontsize=9)
    save(fig, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="primary")
    ap.add_argument("--campaign-a", default="C1b_mattergen_nomask")
    ap.add_argument("--campaign-b", default="C2b_chemforcegen_nomask")
    ap.add_argument("--name-a", default="MatterGen")
    ap.add_argument("--name-b", default="ChemForceGen")
    ap.add_argument("--out-root", default=str(WORK_ROOT))
    args = ap.parse_args()
    root = Path(args.out_root)
    man = pd.read_csv(root / "analysis" / f"sample_manifest_{args.tag}.csv", keep_default_na=False, na_values=[""])
    req = man.groupby(["campaign", "system_id"]).size().to_dict()
    s = summarize(man, req)
    ep = element_presence(man)
    fd = root / "figures"
    suffix = "" if args.tag == "primary" else f"_{args.tag}"
    fig_a(s, args.campaign_a, args.campaign_b, args.name_a, args.name_b, fd / f"E1-A_chemical_system_fidelity{suffix}")
    fig_b(s, args.campaign_a, args.campaign_b, args.name_a, args.name_b, fd / f"E1-B_failure_analysis{suffix}")
    fig_c(ep, args.campaign_a, args.campaign_b, args.name_a, args.name_b, fd / f"E1-C_element_presence_heatmap{suffix}")
    print("figures written to", fd)


if __name__ == "__main__":
    main()
