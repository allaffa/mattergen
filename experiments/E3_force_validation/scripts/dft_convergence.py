#!/usr/bin/env python
"""Convergence of the DFT forces with respect to the E2/E3 VASP settings.

`make` writes, for a few random structures per system of configs/dft_subset.csv, the production settings (base) and
variants that change one setting at a time, plus `tight`, which tightens cutoff, k-points, projection and SCF together.
`analyze` compares the force RMS of every variant with `base` and with `tight`."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

E3_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E3_ROOT.parent / "E2_near_equilibrium" / "scripts"))
import make_vasp_inputs as mvi  # noqa: E402

ROOT = E3_ROOT / "results" / "dft_convergence"
DENSE = {0.30: 0.20, 0.20: 0.15}
SMEARING = {0: {"ISMEAR": 1, "SIGMA": 0.10}, 1: {"ISMEAR": 0, "SIGMA": 0.05}}
MOMENTS = {"Ti": 1.0, "V": 2.0, "Nb": 1.0, "Ta": 1.0, "Zr": 1.0, "Hf": 1.0}
VARIANTS = {
    "tight": lambda inc: {"ENCUT": 680, "KSPACING": DENSE[inc["KSPACING"]], "LREAL": ".FALSE.", "EDIFF": "1E-7"},
    "kpoints": lambda inc: {"KSPACING": DENSE[inc["KSPACING"]]},
    "cutoff": lambda inc: {"ENCUT": 680},
    "projection": lambda inc: {"LREAL": ".FALSE."},
    "smearing": lambda inc: SMEARING[inc["ISMEAR"]],
    "spin": lambda inc: {"ISPIN": 2, "LORBIT": 11},
    "base": lambda inc: {},
}


def make(per_system: int, max_atoms: int, seed: int) -> None:
    import ase.io

    subset = pd.read_csv(E3_ROOT / "configs" / "dft_subset.csv")
    subset = subset[subset.num_atoms <= max_atoms]
    rule, magnetic, order = mvi.incar_for, mvi.MAGNETIC, []
    for variant, change in VARIANTS.items():
        for system_id, group in subset.groupby("system_id"):
            for r in group.sample(per_system, random_state=seed + int(system_id[1:])).itertuples():
                atoms = ase.io.read(Path(r.root) / r.structure_path, index=int(r.structure_frame), format="extxyz")
                assert atoms.info["sample_id"] == r.sample_id
                if variant == "spin" and not set(atoms.get_chemical_symbols()) & set(MOMENTS):
                    continue
                mvi.incar_for = lambda symbols, c=change: (lambda inc: inc | c(inc))(rule(symbols))
                mvi.MAGNETIC = MOMENTS if variant == "spin" else magnetic
                d = ROOT / variant / system_id / r.sample_id
                if not (d / "INCAR").exists():
                    mvi.write_inputs(atoms, d, r.sample_id)
                order.append((system_id != "M3", d))
    # Slowest first (variant order above, metallic alloy before the rest), so that they fit in the walltime.
    ranked = [d for _, d in sorted(order, key=lambda x: x[0])]
    (ROOT / "worklist.txt").write_text("".join(f"{d}\n" for d in ranked))
    print(f"{len(ranked)} calculations -> {ROOT}")


def forces(d: Path):
    from ase.io import read

    if not (d / "DONE").exists() or "aborting loop because EDIFF is reached" not in (d / "OUTCAR").read_text(errors="ignore"):
        return None
    return read(d / "vasprun.xml", format="vasp-xml", index=-1).get_forces()


def rms(f: np.ndarray) -> float:
    return float(np.sqrt((f**2).sum(1).mean()))


def analyze(out: Path) -> None:
    found = {(p.parent.parent.parent.name, p.parent.parent.name, p.parent.name): forces(p.parent) for p in ROOT.glob("*/*/*/INCAR")}
    rows = []
    for reference in ("tight", "base"):
        for (variant, system_id, sample_id), f in found.items():
            ref = found.get((reference, system_id, sample_id))
            if variant == reference or f is None or ref is None:
                continue
            rows.append({"reference": reference, "variant": variant, "system_id": system_id, "sample_id": sample_id,
                         "force_rms": rms(f), "reference_force_rms": rms(ref), "relative_change": rms(f) / rms(ref) - 1,
                         "log10_change": np.log10(rms(f) / rms(ref)), "difference_rms": rms(f - ref)})
    table = pd.DataFrame(rows).sort_values(["reference", "variant", "system_id", "sample_id"])
    table.to_csv(out / "dft_convergence.csv", index=False)
    size = table.assign(rel=100 * table.relative_change.abs(), dex=table.log10_change.abs())
    print("finished:", {v: sum(f is not None for k, f in found.items() if k[0] == v) for v in VARIANTS})
    print("|relative change| of force RMS in %, |log10 change| in dex, RMS vector difference in eV/A")
    print(size.groupby(["reference", "variant"]).agg(n=("rel", "size"), median_pct=("rel", "median"), p90_pct=("rel", lambda v: v.quantile(0.9)),
          max_pct=("rel", "max"), max_dex=("dex", "max"), median_diff=("difference_rms", "median"), max_diff=("difference_rms", "max")).round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["make", "analyze"])
    ap.add_argument("--per-system", type=int, default=3)
    ap.add_argument("--max-atoms", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--out", type=Path, default=E3_ROOT / "analysis")
    a = ap.parse_args()
    make(a.per_system, a.max_atoms, a.seed) if a.action == "make" else analyze(a.out)
