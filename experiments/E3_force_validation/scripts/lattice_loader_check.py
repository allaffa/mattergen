#!/usr/bin/env python
"""Did the training loader distort the crystals? (experiments/LATTICE_ISSUE.md)

HydraGNNAdiosCrystalDataset returned the transposed lattice. Each sampled OMat24 training structure is rebuilt three ways:
`crystal` (as stored), `seen` (transposed lattice, what the model was trained on) and `fixed` (lattice not transposed).
A MACE model trained on OMat24 then gives the RMS force of each, to compare with the stored DFT force.

  lattice_loader_check.py sample     # needs adios2 (E1/E3 environment)
  lattice_loader_check.py forces     # needs mace-torch (.venv-mace)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

E3_ROOT = Path(__file__).resolve().parents[1]
REPO = E3_ROOT.parents[1]
KINDS = ("crystal", "seen", "fixed")


def sample(args) -> None:
    import ase.io
    import torch
    from ase import Atoms

    from mattergen.common.data.adiosDataset import HydraGNNAdiosCrystalDataset
    from mattergen.common.utils.data_utils import compute_lattice_polar_decomposition

    dataset = HydraGNNAdiosCrystalDataset(str(REPO / "datasets" / "OMat24-v2.bp"), "trainset", properties=["force_rms"])
    rng = np.random.default_rng(args.seed)
    frames = []
    while len(frames) < len(KINDS) * args.n:
        idx = int(rng.integers(0, len(dataset)))
        numbers, pos, cell, forces = dataset._read_sample(idx)
        if len(numbers) > args.max_atoms:
            continue
        frac = torch.linalg.solve(cell.T, pos.T).T % 1.0
        cells = {"crystal": cell, "seen": compute_lattice_polar_decomposition(cell.T[None])[0],
                 "fixed": compute_lattice_polar_decomposition(cell[None])[0]}
        cells = {k: v.double().numpy() for k, v in cells.items()}
        metric = {k: v @ v.T for k, v in cells.items()}
        change = np.abs(metric["seen"] - metric["crystal"]).max() / np.abs(metric["crystal"]).max()
        label = float(forces.square().sum(-1).mean().sqrt())
        frames += [Atoms(numbers.numpy(), scaled_positions=frac.double().numpy(), cell=cells[k], pbc=True,
                         info=dict(kind=k, idx=idx, dft_force_rms=label, metric_change=float(change))) for k in KINDS]
    ase.io.write(args.structures, frames)
    print("structures", len(frames) // len(KINDS))


def forces(args) -> None:
    import ase.io
    import pandas as pd
    from mace.calculators import MACECalculator

    calc = MACECalculator(model_paths=[args.model], device="cpu", default_dtype="float32")
    rows = {}
    for atoms in ase.io.read(args.structures, index=":"):
        info = dict(atoms.info)
        atoms.calc = calc
        row = rows.setdefault(info["idx"], {k: info[k] for k in ("idx", "dft_force_rms", "metric_change")})
        row[f"mlip_{info['kind']}"] = float(np.sqrt((atoms.get_forces() ** 2).sum(1).mean()))
    df = pd.DataFrame(rows.values())
    df.to_csv(E3_ROOT / "analysis" / "lattice_loader_check.csv", index=False, float_format="%.6g")

    used = df[df.dft_force_rms > 0.05]
    distorted = used.metric_change > 0.01
    print(f"{len(df)} structures; {len(used)} with DFT force > 0.05 eV/A; {distorted.sum()} of those distorted by > 1%")
    for name, part in (("all", used), ("distorted", used[distorted]), ("undistorted", used[~distorted])):
        for kind in KINDS:
            error = np.log10(part[f"mlip_{kind}"].clip(lower=1e-6) / part.dft_force_rms).abs()
            print(f"{name:12s} {kind:8s} n {len(part):3d}  within 2x {100 * (error <= np.log10(2)).mean():3.0f}%  typical error {10 ** error.median():.2f}x")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("sample", "forces"))
    ap.add_argument("--structures", default="/tmp/lattice_loader_check.extxyz")
    ap.add_argument("--model", default=str(E3_ROOT / "mlip_artifacts" / "mace" / "small-omat-0.model"))
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--max-atoms", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    {"sample": sample, "forces": forces}[args.stage](args)
