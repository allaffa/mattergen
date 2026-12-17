#!/usr/bin/env python
"""Verify that stored configurations can be recovered from disk and match the lossless raw arrays.

Checks, for every successfully generated sample: extxyz frame <-> manifest sample id, atomic numbers,
fractional coordinates (mod 1) and cell volume against raw.npz. Writes a JSON report.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import ase.io
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e1lib.chem import WORK_ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", default=str(WORK_ROOT), help="directory the manifest paths are relative to")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    man = pd.read_csv(args.manifest, keep_default_na=False, na_values=[""])
    man = man[man.generation_status == "success"]
    root = Path(args.root)
    rep = {"n_checked": 0, "n_ok": 0, "problems": []}
    for (sp, rp), g in man.groupby(["structure_path", "raw_path"], dropna=False):
        raw = np.load(root / rp, allow_pickle=False) if isinstance(rp, str) else None
        frames = ase.io.read(root / sp, index=":", format="extxyz") if isinstance(sp, str) else []
        n = raw["num_atoms"]
        off = np.concatenate([[0], np.cumsum(n)])
        for _, r in g.iterrows():
            rep["n_checked"] += 1
            i = int(r.raw_index)
            probs = []
            if raw["sample_ids"][i] != r.sample_id:
                probs.append("raw sample id mismatch")
            if isinstance(sp, str) and int(r.structure_frame) >= 0:
                a = frames[int(r.structure_frame)]
                if a.info.get("sample_id") != r.sample_id:
                    probs.append("extxyz sample id mismatch")
                z = raw["atomic_numbers"][off[i] : off[i + 1]].astype(int)
                if not np.array_equal(a.numbers, z):
                    probs.append("atomic numbers differ")
                f = raw["frac_coords"][off[i] : off[i + 1]]
                d = (a.get_scaled_positions(wrap=False) - f + 0.5) % 1.0 - 0.5
                if np.isfinite(f).all() and np.abs(d).max() > 1e-4:
                    probs.append(f"fractional coordinates differ (max {np.abs(d).max():.2e})")
                cr, cx = np.asarray(raw["cell"][i], dtype=float), np.asarray(a.cell, dtype=float)
                # Gram matrices are invariant under the rigid rotation applied when writing the extxyz cell.
                gr, gx = cr @ cr.T, cx @ cx.T
                if np.isfinite(gr).all() and np.abs(gr - gx).max() > 1e-4 * max(np.abs(gr).max(), 1.0):
                    probs.append("cell metric (lengths/angles) differs")
            elif r.structural_valid:
                probs.append("valid structure without extxyz frame")
            if probs:
                rep["problems"].append({"sample_id": r.sample_id, "problems": probs})
            else:
                rep["n_ok"] += 1
    json.dump(rep, open(args.out, "w"), indent=1)
    print(f"checked {rep['n_checked']} samples: ok={rep['n_ok']} problems={len(rep['problems'])}")
    sys.exit(1 if rep["problems"] else 0)


if __name__ == "__main__":
    main()
