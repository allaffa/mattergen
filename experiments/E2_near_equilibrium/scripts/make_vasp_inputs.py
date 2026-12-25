#!/usr/bin/env python
"""VASP single-point inputs for a stratified subset of generated structures (geometry untouched).

INCAR follows the matsim-agents single-point template (PREC=Accurate, ENCUT=520, EDIFF=1e-6,
KSPACING=0.30, KGAMMA) with its composition rules: metallic systems ISMEAR=1/SIGMA=0.10/KSPACING=0.20,
ISPIN=2 with ferromagnetic initial moments when a 3d magnetic element is present.
POTCARs: PBE.64 with the matsim-agents variant preference list.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

E2_ROOT = Path(__file__).resolve().parents[1]
# Frontier location by default; set VASP_POTCAR_DIR elsewhere (e3_vasp_aurora.pbs documents the Aurora one).
POTCAR_DIR = Path(os.environ.get("VASP_POTCAR_DIR", "/lustre/orion/lrn110/proj-shared/VASP/potcar"))
# matsim-agents vasp_io.resolve_potcar_paths preference order (first existing wins)
POTCAR_VARIANTS = {"Ba": ["Ba_sv"], "Ca": ["Ca_sv", "Ca_pv"], "Sr": ["Sr_sv"], "K": ["K_sv", "K_pv"], "Rb": ["Rb_sv", "Rb_pv"],
                   "Cs": ["Cs_sv"], "Na": ["Na_pv"], "Li": ["Li_sv"], "Pb": ["Pb_d"], "Bi": ["Bi_d"], "In": ["In_d"], "Tl": ["Tl_d"],
                   "Hf": ["Hf_pv"], "Zr": ["Zr_sv"], "Y": ["Y_sv"], "Sc": ["Sc_sv"], "Nb": ["Nb_pv"], "Ta": ["Ta_pv"], "V": ["V_sv"],
                   "Ti": ["Ti_sv"], "Mo": ["Mo_pv"], "W": ["W_sv"], "Ga": ["Ga_d"], "Ge": ["Ge_d"]}
METALLIC = {"Li", "Na", "K", "Rb", "Cs", "Be", "Mg", "Ca", "Sr", "Ba", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
            "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
            "Al", "Ga", "In", "Sn", "Tl", "Pb", "Bi", "La", "Ce"}
MAGNETIC = {"Cr": 3.0, "Mn": 5.0, "Fe": 4.0, "Co": 3.0, "Ni": 2.0}
NONMETAL_ANIONS = {"H", "B", "C", "N", "O", "F", "P", "S", "Cl", "Se", "Br", "Te", "I"}

INCAR_BASE = {"PREC": "Accurate", "ENCUT": 520, "EDIFF": "1E-6", "ALGO": "Normal", "NELM": 200, "NELMIN": 4, "LREAL": "Auto",
              "LWAVE": ".FALSE.", "LCHARG": ".FALSE.", "KGAMMA": ".TRUE.", "NSW": 0, "IBRION": -1, "ISYM": 0, "LASPH": ".TRUE."}


def potcar_for(el: str) -> Path:
    for name in POTCAR_VARIANTS.get(el, []) + [el]:
        p = POTCAR_DIR / name / "POTCAR"
        if p.is_file():
            return p
    raise FileNotFoundError(f"no PBE.64 POTCAR for {el}")


def incar_for(symbols: list[str]) -> dict:
    els = set(symbols)
    inc = dict(INCAR_BASE)
    metallic = bool(els & METALLIC) and not (els & NONMETAL_ANIONS)
    inc |= {"ISMEAR": 1, "SIGMA": 0.10, "KSPACING": 0.20} if metallic else {"ISMEAR": 0, "SIGMA": 0.05, "KSPACING": 0.30}
    if els & set(MAGNETIC):
        inc |= {"ISPIN": 2, "LORBIT": 11}
    else:
        inc |= {"ISPIN": 1, "LORBIT": 0}
    return inc


def write_inputs(atoms, d: Path, sample_id: str) -> dict:
    import ase.io

    d.mkdir(parents=True, exist_ok=True)
    order = sorted(set(atoms.get_chemical_symbols()), key=atoms.get_chemical_symbols().index)
    idx = np.concatenate([[i for i, s in enumerate(atoms.get_chemical_symbols()) if s == el] for el in order])
    at = atoms[idx]
    ase.io.write(d / "POSCAR", at, format="vasp", direct=True, sort=False)
    inc = incar_for(at.get_chemical_symbols())
    if inc["ISPIN"] == 2:
        inc["MAGMOM"] = " ".join(f"{sum(1 for s in at.get_chemical_symbols() if s == el)}*{MAGNETIC.get(el, 0.0)}" for el in order)
    pots = [potcar_for(el) for el in order]
    with open(d / "POTCAR", "wb") as f:
        for p in pots:
            f.write(p.read_bytes())
    meta = {"sample_id": sample_id, "elements": order, "potcars": [p.parent.name for p in pots], "incar": inc, "num_atoms": len(at)}
    json.dump(meta, open(d / "meta.json", "w"), indent=1)
    # INCAR marks a complete input set (skipped on rerun, picked up by e2_vasp.sbatch), so it is published last.
    (d / "INCAR.tmp").write_text("".join(f"{k} = {v}\n" for k, v in inc.items()))
    os.replace(d / "INCAR.tmp", d / "INCAR")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default=str(E2_ROOT / "configs" / "dft_subset.csv"), help="columns: sample_id, campaign, system_id, structure_path, structure_frame, root")
    ap.add_argument("--out", default=str(E2_ROOT / "results" / "dft"))
    args = ap.parse_args()
    import ase.io

    sub = pd.read_csv(args.subset)
    cache: dict = {}
    n = 0
    for r in sub.itertuples():
        d = Path(args.out) / r.campaign / r.system_id / r.sample_id
        if (d / "INCAR").exists():
            continue
        key = (r.root, r.structure_path)
        if key not in cache:
            cache = {key: ase.io.read(Path(r.root) / r.structure_path, index=":", format="extxyz")}
        at = cache[key][int(r.structure_frame)]
        assert at.info["sample_id"] == r.sample_id
        write_inputs(at, d, r.sample_id)
        n += 1
    print(f"wrote {n} VASP input sets under {args.out}")


if __name__ == "__main__":
    main()
