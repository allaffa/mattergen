#!/usr/bin/env python
"""Short memory-capacity / throughput test: worst-case (20-atom) batches, few reverse-diffusion steps.

Memory and time per step do not depend on the number of steps, so N is reduced (D3PM schedule and sampler
together) and the full-run time is extrapolated to N=1000.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_generation import CampaignRuntime, E1_ROOT, env_info  # noqa: E402
from e1lib.plan import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan-config", default=str(E1_ROOT / "configs" / "plan_config_E1.json"))
    ap.add_argument("--campaign", default="C2_chemforcegen")
    ap.add_argument("--batch-sizes", default="50,100,125,200,250,500")
    ap.add_argument("--n-steps", type=int, default=10)
    ap.add_argument("--atoms", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import torch

    cfg = json.load(open(args.plan_config))
    results = {"env": env_info(), "campaign": args.campaign, "n_steps": args.n_steps, "atoms": args.atoms, "runs": []}
    for bs in [int(x) for x in args.batch_sizes.split(",")]:
        rt = CampaignRuntime(cfg, args.campaign, Path("/tmp") / "e1_memtest_prov", bs, n_steps=args.n_steps)
        rows = [{"num_atoms": args.atoms, "seed": 0, "batch_seed": 1234, "index": i} for i in range(bs)]
        rec = {"batch_size": bs}
        try:
            torch.cuda.empty_cache()
            t0 = time.time()
            n_atoms, z, frac, cell, timing = rt.sample_batch("M3", rows, 1234)
            wall = time.time() - t0
            rec.update(ok=True, wall_s=wall, s_per_step=wall / args.n_steps, est_wall_s_N1000=wall / args.n_steps * 1000, **timing)
        except torch.OutOfMemoryError as e:
            rec.update(ok=False, error=f"OOM: {str(e)[:200]}")
        print(json.dumps(rec), flush=True)
        results["runs"].append(rec)
        del rt
        torch.cuda.empty_cache()
    json.dump(results, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
