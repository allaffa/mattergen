#!/usr/bin/env python
"""Build the deterministic sample plan (atom counts, ids, seeds, batches) shared by all campaigns."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e1lib.chem import PLAN_ID, SYSTEMS, WORK_ROOT  # noqa: E402
from e1lib.plan import atom_count_distribution, build_system_plan, load_atom_count_inputs, load_config  # noqa: E402

E1_ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(WORK_ROOT / "configs" / "e1_config.yaml"))
    ap.add_argument("--out-dir", default=str(WORK_ROOT / "configs"))
    ap.add_argument("--plan-id", default=PLAN_ID)
    ap.add_argument("--n-samples", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--base-seed", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.plan_id:
        cfg["plan_id"] = args.plan_id
    if args.base_seed is not None:
        cfg["base_seed"] = args.base_seed
    n = args.n_samples or cfg["n_samples_per_system"]
    bs = args.batch_size or cfg["batch_size"]
    cfg["n_samples_per_system"], cfg["batch_size"] = n, bs

    stats, glob = load_atom_count_inputs(cfg, WORK_ROOT)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dists, rows = {}, []
    for sid in SYSTEMS:
        d = atom_count_distribution(stats, sid, cfg, glob)
        dists[sid] = d
        rows.extend(build_system_plan(cfg, sid, d, n, bs))
    tag = cfg["plan_id"]
    with open(out / f"atom_count_distributions_{tag}.json", "w") as f:
        json.dump({"plan_id": tag, "base_seed": cfg["base_seed"], "distributions": dists}, f, indent=1)
    with open(out / f"sample_plan_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / f"plan_config_{tag}.json", "w") as f:
        json.dump(cfg, f, indent=1)
    for sid, d in dists.items():
        print(sid, d["system"], d["source"], d["support"], "n_support=", d["n_omat24_configs_in_support"])
    print(f"wrote {len(rows)} planned samples to {out}")


if __name__ == "__main__":
    main()
