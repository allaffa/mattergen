#!/usr/bin/env python
"""Progress of the production campaigns: committed batches / planned batches per campaign and system."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e1lib import store  # noqa: E402
from e1lib.chem import PLAN_ID, SYSTEMS, WORK_ROOT  # noqa: E402
from e1lib.plan import batches_of  # noqa: E402
from run_generation import read_plan  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--results-root", default=str(WORK_ROOT / "results"))
ap.add_argument("--plan-csv", default=str(WORK_ROOT / "configs" / f"sample_plan_{PLAN_ID}.csv"))
ap.add_argument("--campaigns", default="C1_mattergen,C2_chemforcegen,C1b_mattergen_nomask,C2b_chemforcegen_nomask")
a = ap.parse_args()
plan = read_plan(Path(a.plan_csv))
for c in a.campaigns.split(","):
    done = tot = claimed = 0
    for sid in SYSTEMS:
        for b in batches_of(plan[sid]):
            tot += 1
            done += store.is_complete(store.batch_path(Path(a.results_root), c, sid, b))
            claimed += store.claim_path(Path(a.results_root), c, sid, b).exists()
    print(f"{c}: {done}/{tot} batches committed, {claimed} claimed")
