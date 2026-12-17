#!/usr/bin/env python
"""Metadata-only scan of OMat24 (HydraGNN ADIOS2 format) for the E1 chemical systems.

Reads only ``<split>/natoms`` and ``<split>/atomic_numbers`` in contiguous blocks
(never positions, forces, graphs or the 118-wide chemical_composition vector).
Per structure the set of elements is reduced to a 128-bit mask; masks are compared
with the target systems. Results are cached as JSON for reuse by later experiments.

Outputs (in --out-dir):
  omat24_chemsys_stats.json   per-system train/val statistics (exact system + supersets)
  omat24_global_natoms_hist.json  global atom-count histograms per split
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e1lib.chem import SYSTEMS, element_mask, symbols_to_z  # noqa: E402

SPLITS = {"train": "trainset", "val": "valset"}
QUANTILES = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
MAX_NATOMS = 512


def _block_masks(z: np.ndarray, starts: np.ndarray):
    zi = z.astype(np.int64)
    lo = np.where(zi < 64, np.left_shift(np.uint64(1), np.clip(zi, 0, 63).astype(np.uint64)), np.uint64(0))
    hi = np.where(zi >= 64, np.left_shift(np.uint64(1), np.clip(zi - 64, 0, 63).astype(np.uint64)), np.uint64(0))
    return np.bitwise_or.reduceat(lo, starts), np.bitwise_or.reduceat(hi, starts)


def scan_range(args):
    path, prefix, start, count, atom_offset, targets = args
    import adios2

    f = adios2.FileReader(path)
    natoms = np.asarray(f.read(f"{prefix}/natoms", start=[start], count=[count], step_selection=[0, 1])).astype(np.int64)
    total = int(natoms.sum())
    z = np.asarray(
        f.read(f"{prefix}/atomic_numbers", start=[atom_offset, 0], count=[total, 1], step_selection=[0, 1])
    ).reshape(-1)
    z = np.rint(z).astype(np.int64)
    starts = np.concatenate([[0], np.cumsum(natoms)[:-1]])
    lo, hi = _block_masks(z, starts)
    out = {"n": int(count), "natoms_hist": np.bincount(np.clip(natoms, 0, MAX_NATOMS), minlength=MAX_NATOMS + 1).tolist(), "systems": {}}
    for sid, t in targets.items():
        tlo, thi = np.uint64(t["lo"]), np.uint64(t["hi"])
        exact = (lo == tlo) & (hi == thi)
        sup = ((lo & tlo) == tlo) & ((hi & thi) == thi)
        entry = {
            "n_exact": int(exact.sum()),
            "n_superset": int(sup.sum()),
            "natoms_exact_hist": np.bincount(np.clip(natoms[exact], 0, MAX_NATOMS), minlength=MAX_NATOMS + 1).tolist(),
            "natoms_superset_hist": np.bincount(np.clip(natoms[sup], 0, MAX_NATOMS), minlength=MAX_NATOMS + 1).tolist(),
            "compositions": {},
        }
        idx = np.nonzero(exact)[0]
        elems = sorted(t["z"])
        comps: Counter = Counter()
        for i in idx:
            zz = z[starts[i] : starts[i] + natoms[i]]
            counts = [int((zz == e).sum()) for e in elems]
            g = math.gcd(*counts)
            comps[",".join(str(c // g) for c in counts)] += 1
        entry["compositions"] = dict(comps)
        out["systems"][sid] = entry
    return out


def split_size(path, prefix):
    import adios2

    f = adios2.FileReader(path)
    v = f.available_variables()
    return int(str(v[f"{prefix}/natoms"]["Shape"]).replace(",", " ").split()[0])


def prefix_natoms_offsets(path, prefix, n, block):
    """Atom offset at the start of every block (reads natoms once, int32)."""
    import adios2

    f = adios2.FileReader(path)
    offs = [0]
    acc = 0
    chunk = 5_000_000
    for s in range(0, n, chunk):
        c = min(chunk, n - s)
        nat = np.asarray(f.read(f"{prefix}/natoms", start=[s], count=[c], step_selection=[0, 1])).astype(np.int64)
        cs = np.concatenate([[0], np.cumsum(nat)])
        first = ((s + block - 1) // block) * block  # first global block boundary inside [s, s + c)
        for b in range(max(first, block), s + c, block):
            offs.append(acc + int(cs[b - s]))
        acc += int(cs[-1])
    return offs, acc


def quantiles_from_hist(hist, qs=QUANTILES):
    h = np.asarray(hist, dtype=np.int64)
    n = int(h.sum())
    if n == 0:
        return None
    cdf = np.cumsum(h)
    values = np.arange(len(h))
    nz = values[h > 0]
    res = {"n": n, "min": int(nz.min()), "max": int(nz.max()), "mean": float((h * values).sum() / n)}
    res["median"] = int(values[np.searchsorted(cdf, 0.5 * n)])
    res["quantiles"] = {str(q): int(values[np.searchsorted(cdf, q * n)]) for q in qs}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--block", type=int, default=1_000_000)
    ap.add_argument("--max-blocks", type=int, default=0, help="debug: limit blocks per split")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = {}
    for sid, spec in SYSTEMS.items():
        lo, hi = element_mask(spec["elements"])
        targets[sid] = {"lo": int(lo), "hi": int(hi), "z": symbols_to_z(spec["elements"])}

    t0 = time.time()
    result = {"data_path": os.path.abspath(args.data), "block": args.block, "splits": {}}
    glob_hist = {}
    for split, prefix in SPLITS.items():
        n = split_size(args.data, prefix)
        offs, total_atoms = prefix_natoms_offsets(args.data, prefix, n, args.block)
        jobs = []
        for bi, s in enumerate(range(0, n, args.block)):
            if args.max_blocks and bi >= args.max_blocks:
                break
            c = min(args.block, n - s)
            jobs.append((args.data, prefix, s, c, offs[bi], targets))
        print(f"[{time.time()-t0:7.1f}s] {split}: {n} structures, {total_atoms} atoms, {len(jobs)} blocks", flush=True)
        agg = {"n": 0, "natoms_hist": np.zeros(MAX_NATOMS + 1, dtype=np.int64), "systems": {}}
        with ProcessPoolExecutor(args.workers) as ex:
            for k, r in enumerate(ex.map(scan_range, jobs)):
                agg["n"] += r["n"]
                agg["natoms_hist"] += np.asarray(r["natoms_hist"])
                for sid, e in r["systems"].items():
                    a = agg["systems"].setdefault(
                        sid,
                        {
                            "n_exact": 0,
                            "n_superset": 0,
                            "natoms_exact_hist": np.zeros(MAX_NATOMS + 1, dtype=np.int64),
                            "natoms_superset_hist": np.zeros(MAX_NATOMS + 1, dtype=np.int64),
                            "compositions": Counter(),
                        },
                    )
                    a["n_exact"] += e["n_exact"]
                    a["n_superset"] += e["n_superset"]
                    a["natoms_exact_hist"] += np.asarray(e["natoms_exact_hist"])
                    a["natoms_superset_hist"] += np.asarray(e["natoms_superset_hist"])
                    a["compositions"].update(e["compositions"])
                if k % 10 == 0:
                    print(f"[{time.time()-t0:7.1f}s] {split}: {k+1}/{len(jobs)} blocks", flush=True)
        result["splits"][split] = {"n_structures_scanned": agg["n"], "n_structures_total": n, "n_atoms_total": total_atoms}
        glob_hist[split] = agg["natoms_hist"].tolist()
        result["splits"][split]["systems"] = {}
        for sid, a in agg["systems"].items():
            result["splits"][split]["systems"][sid] = {
                "n_exact": a["n_exact"],
                "n_superset": a["n_superset"],
                "n_distinct_compositions_exact": len(a["compositions"]),
                "compositions_exact_top": dict(a["compositions"].most_common(25)),
                "natoms_exact_hist": {int(i): int(v) for i, v in enumerate(a["natoms_exact_hist"]) if v},
                "natoms_superset_hist": {int(i): int(v) for i, v in enumerate(a["natoms_superset_hist"]) if v},
                "natoms_exact_summary": quantiles_from_hist(a["natoms_exact_hist"]),
                "natoms_superset_summary": quantiles_from_hist(a["natoms_superset_hist"]),
            }
    result["elapsed_s"] = time.time() - t0
    result["global_natoms_summary"] = {s: quantiles_from_hist(h) for s, h in glob_hist.items()}
    with open(out_dir / "omat24_chemsys_stats.json", "w") as f:
        json.dump(result, f, indent=1)
    with open(out_dir / "omat24_global_natoms_hist.json", "w") as f:
        json.dump({s: {int(i): int(v) for i, v in enumerate(h) if v} for s, h in glob_hist.items()}, f)
    print(f"done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
