#!/usr/bin/env python
"""VASP single-point inputs with the OMat24 settings, i.e. the DFT level the generated forces are conditioned on.

INCAR, KPOINTS and POTCAR symbols come from Meta's own OMat24StaticSet (package fairchem-data-omat 0.2.0): spin-polarised
PBE (+U only for Co/Cr/Fe/Mn/Mo/Ni/V/W oxides and fluorides), 520 eV, tetrahedron smearing, 64 k-points per A^-3.
force_gamma=True follows the OMat24 authors' note that all OMat24 grids are Gamma-centred (default in fairchem main).
Needs pymatgen, and the package in .pydeps:
  pip install --no-deps --target experiments/E3_force_validation/.pydeps fairchem-data-omat==0.2.0
POTCARs are read from VASP_POTCAR_DIR; any that is not in the PBE_54 release used by OMat24 is recorded in meta.json."""
from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path

import pandas as pd

E3_ROOT = Path(__file__).resolve().parents[1]
RELEASE = "PBE_54_W_HASH"


def load_input_set():
    # fairchem is a namespace shared with fairchem-core, so load the module from its file.
    import importlib.util

    path = E3_ROOT / ".pydeps" / "fairchem" / "data" / "omat" / "vasp" / "sets.py"
    spec = importlib.util.spec_from_file_location("omat24_sets", path)
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.OMat24StaticSet


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subset", type=Path, default=E3_ROOT / "configs" / "dft_subset.csv")
    ap.add_argument("--out", type=Path, default=E3_ROOT / "results" / "dft_omat24")
    args = ap.parse_args()
    import ase.io
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.io.vasp.inputs import PotcarSingle

    warnings.filterwarnings("ignore")
    OMat24StaticSet = load_input_set()
    potcar_dir = Path(os.environ["VASP_POTCAR_DIR"])
    releases: dict[str, bool] = {}
    written = 0
    for (root, path), group in pd.read_csv(args.subset).groupby(["root", "structure_path"]):
        frames = ase.io.read(Path(root) / path, index=":", format="extxyz")
        for r in group.itertuples():
            d = args.out / r.campaign / r.system_id / r.sample_id
            if (d / "INCAR").exists():
                continue
            atoms = frames[int(r.structure_frame)]
            assert atoms.info["sample_id"] == r.sample_id
            inputs = OMat24StaticSet(structure=AseAtomsAdaptor.get_structure(atoms), force_gamma=True)
            symbols, incar, kpoints = inputs.potcar_symbols, inputs.incar, inputs.kpoints
            for s in symbols:
                if s not in releases:
                    releases[s] = RELEASE in PotcarSingle.from_file(str(potcar_dir / s / "POTCAR")).identify_potcar(mode="data")[0]
            d.mkdir(parents=True, exist_ok=True)
            inputs.poscar.write_file(d / "POSCAR", significant_figures=16)
            kpoints.write_file(str(d / "KPOINTS"))
            (d / "POTCAR").write_bytes(b"".join((potcar_dir / s / "POTCAR").read_bytes() for s in symbols))
            meta = {"sample_id": r.sample_id, "elements": inputs.poscar.site_symbols, "potcars": symbols, "num_atoms": len(atoms),
                    "incar": {k: str(v) if not isinstance(v, (int, float, bool, list, dict)) else v for k, v in incar.items()},
                    "kpoints": [int(k) for k in kpoints.kpts[0]], "potcars_not_in_omat24_release": [s for s in symbols if not releases[s]]}
            (d / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
            incar.write_file(str(d / "INCAR.tmp"))
            os.replace(d / "INCAR.tmp", d / "INCAR")  # published last: marks a complete input set
            written += 1
    print(f"wrote {written} input sets under {args.out}")
    print("POTCARs not in the OMat24 release:", [s for s, ok in releases.items() if not ok] or "none")


if __name__ == "__main__":
    main()
