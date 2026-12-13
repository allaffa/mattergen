#!/usr/bin/env python
"""RMS atomic-force statistics of OMat24 (train + val) for the E1/E2 chemical systems.

Per configuration: force_rms = sqrt(mean_i |F_i|^2), identical to
mattergen.common.data.adiosDataset (the quantity ChemForceGen was trained to condition on).
Reads natoms, atomic_numbers and forces in contiguous blocks; nothing else.

Outputs (in --out-dir):
  omat24_force_rms_values.npz   per (split, system, natoms<=20 flag) raw force_rms values
  omat24_force_rms_global.json  global log10(force_rms) histograms per split
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

E1_SCRIPTS = Path(__file__).resolve().parents[2] / "E1_chemical_fidelity" / "scripts"
sys.path.insert(0, str(E1_SCRIPTS))
from e1lib.chem import SYSTEMS, element_mask, symbols_to_z  # noqa: E402
from scan_omat24 import SPLITS, _block_masks, prefix_natoms_offsets, split_size  # noqa: E402

LOG_EDGES = np.round(np.arange(-8.0, 3.0 + 1e-9, 0.01), 2)  # log10(eV/Angstrom)


def scan_range(args):
    path, prefix, start, count, atom_offset, targets = args
    import adios2

    f = adios2.FileReader(path)
    natoms = np.asarray(f.read(f"{prefix}/natoms", start=[start], count=[count], step_selection=[0, 1])).astype(np.int64)
    total = int(natoms.sum())
    z = np.rint(np.asarray(f.read(f"{prefix}/atomic_numbers", start=[atom_offset, 0], count=[total, 1], step_selection=[0, 1])).reshape(-1)).astype(np.int64)
    forces = np.asarray(f.read(f"{prefix}/forces", start=[atom_offset, 0], count=[total, 3], step_selection=[0, 1]), dtype=np.float64).reshape(-1, 3)
    starts = np.concatenate([[0], np.cumsum(natoms)[:-1]])
    rms = np.sqrt(np.add.reduceat((forces * forces).sum(1), starts) / natoms)
    lo, hi = _block_masks(z, starts)
    out = {"n": int(count), "hist": np.histogram(np.log10(np.clip(rms, 1e-8, None)), bins=LOG_EDGES)[0],
           "hist_le20": np.histogram(np.log10(np.clip(rms[natoms <= 20], 1e-8, None)), bins=LOG_EDGES)[0], "systems": {}}
    for sid, t in targets.items():
        m = (lo == np.uint64(t["lo"])) & (hi == np.uint64(t["hi"]))
        out["systems"][sid] = (rms[m].astype(np.float32), natoms[m].astype(np.int16))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--block", type=int, default=500_000)
    ap.add_argument("--max-blocks", type=int, default=0, help="debug: limit blocks per split")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    targets = {}
    for sid, spec in SYSTEMS.items():
        lo, hi = element_mask(spec["elements"])
        targets[sid] = {"lo": int(lo), "hi": int(hi), "z": symbols_to_z(spec["elements"])}

    t0 = time.time()
    arrays, glob = {}, {"data_path": os.path.abspath(args.data), "log10_edges": LOG_EDGES.tolist(), "splits": {}}
    for split, prefix in SPLITS.items():
        n = split_size(args.data, prefix)
        offs, _ = prefix_natoms_offsets(args.data, prefix, n, args.block)
        jobs = [(args.data, prefix, s, min(args.block, n - s), offs[bi], targets)
                for bi, s in enumerate(range(0, n, args.block)) if not (args.max_blocks and bi >= args.max_blocks)]
        hist = np.zeros(len(LOG_EDGES) - 1, np.int64)
        hist20 = np.zeros_like(hist)
        per = {sid: ([], []) for sid in targets}
        scanned = 0
        with ProcessPoolExecutor(args.workers) as ex:
            for k, r in enumerate(ex.map(scan_range, jobs)):
                scanned += r["n"]
                hist += r["hist"]
                hist20 += r["hist_le20"]
                for sid, (v, na) in r["systems"].items():
                    per[sid][0].append(v)
                    per[sid][1].append(na)
                if k % 20 == 0:
                    print(f"[{time.time()-t0:7.1f}s] {split}: {k+1}/{len(jobs)} blocks", flush=True)
        for sid, (v, na) in per.items():
            arrays[f"{split}/{sid}/force_rms"] = np.concatenate(v) if v else np.zeros(0, np.float32)
            arrays[f"{split}/{sid}/natoms"] = np.concatenate(na) if na else np.zeros(0, np.int16)
        glob["splits"][split] = {"n_structures_total": n, "n_structures_scanned": scanned,
                                 "hist_log10_force_rms": hist.tolist(), "hist_log10_force_rms_natoms_le20": hist20.tolist()}
    np.savez_compressed(out / "omat24_force_rms_values.npz", **arrays)
    glob["elapsed_s"] = time.time() - t0
    json.dump(glob, open(out / "omat24_force_rms_global.json", "w"))
    print(f"done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
