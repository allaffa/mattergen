#!/usr/bin/env python
"""Aggregate worker outputs and produce all numerical artifacts for one campaign pair.

Usage: analyze.py --tag primary --campaign-a C1_mattergen --campaign-b C2_chemforcegen
All outputs are derived from the saved batch manifests; nothing is imputed.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e1lib import store  # noqa: E402
from e1lib.analysis import (  # noqa: E402
    build_full_manifest,
    fidelity_table,
    requested_counts,
    write_diagnostic_tables,
    write_fidelity_tables,
)
from e1lib.metrics import composition_diagnostics, element_presence, omitted_elements, summarize  # noqa: E402
from run_generation import read_plan  # noqa: E402
from e1lib.chem import PLAN_ID, WORK_ROOT  # noqa: E402

E1_ROOT = Path(__file__).resolve().parents[1]


def provenance_summary(results_root: Path, campaigns: list[str]) -> dict:
    metas = []
    for c in campaigns:
        for p in glob.glob(str(results_root / c / "*" / "batches" / "batch_*" / "batch_meta.json")):
            m = json.load(open(p))
            m["_path"] = p
            metas.append(m)
    attempts = []
    for c in campaigns:
        for p in glob.glob(str(results_root / c / "*" / "attempts.jsonl")):
            attempts += [json.loads(l) for l in open(p) if l.strip()]
    ok = [m for m in metas if "sampling_wall_s" in m]
    summ = {
        "n_batches": len(metas),
        "n_batches_failed": sum(1 for m in metas if m.get("status") == "failed"),
        "n_attempt_records": len(attempts),
        "n_attempt_errors": sum(1 for a in attempts if a.get("status") == "error"),
        "attempt_errors": [{k: a.get(k) for k in ("campaign", "system_id", "batch_index", "attempt", "error", "job_id")} for a in attempts if a.get("status") == "error"],
        "job_ids": sorted({str(m["env"]["slurm_job_id"]) for m in metas if m.get("env")} | {str(a.get("job_id")) for a in attempts if a.get("job_id")}),
        "gpus": sorted({m["env"].get("gpu", "") for m in ok}),
        "torch": sorted({m["env"].get("torch", "") for m in ok}), "python": sorted({m["env"].get("python", "") for m in ok}),
        "facility": sorted({m["env"].get("facility", "") for m in ok}),
        "batch_sizes": sorted({m["batch_size"] for m in ok}),
        "total_sampling_wall_s": sum(m["sampling_wall_s"] for m in ok),
        "max_peak_gpu_mem_gib": max([m["peak_gpu_mem_gib"] for m in ok], default=None),
        "per_campaign_wall_s": {c: sum(m["sampling_wall_s"] for m in ok if m["campaign"] == c) for c in campaigns},
        "sampling_config_ids": sorted({m["sampling_config_id"] for m in ok}),
    }
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan-config", default=str(WORK_ROOT / "configs" / f"plan_config_{PLAN_ID}.json"))
    ap.add_argument("--plan-csv", default=str(WORK_ROOT / "configs" / f"sample_plan_{PLAN_ID}.csv"))
    ap.add_argument("--results-root", default=str(WORK_ROOT / "results"))
    ap.add_argument("--campaign-a", default="C1b_mattergen_nomask")
    ap.add_argument("--campaign-b", default="C2b_chemforcegen_nomask")
    ap.add_argument("--name-a", default="MatterGen")
    ap.add_argument("--name-b", default="ChemForceGen")
    ap.add_argument("--tag", default="primary")
    ap.add_argument("--out-root", default=str(WORK_ROOT))
    ap.add_argument("--n-boot", type=int, default=4000)
    args = ap.parse_args()

    out = Path(args.out_root)
    an, tb = out / "analysis", out / "tables"
    an.mkdir(parents=True, exist_ok=True), tb.mkdir(parents=True, exist_ok=True)
    cfg = json.load(open(args.plan_config))
    plan = read_plan(Path(args.plan_csv))
    plan_rows = [r for rows in plan.values() for r in rows]
    camps = [args.campaign_a, args.campaign_b]

    manifest, audit = build_full_manifest(Path(args.results_root), cfg, plan_rows, camps)
    tag = args.tag
    manifest.to_csv(an / f"sample_manifest_{tag}.csv", index=False)
    manifest.to_json(an / f"sample_manifest_{tag}.jsonl", orient="records", lines=True)
    json.dump({k: (v if not isinstance(v, list) else v[:50]) for k, v in audit.items()} | {"n_missing": len(audit["missing"]), "n_duplicates": len(audit["duplicates"]), "n_unexpected": len(audit["unexpected"])},
              open(an / f"manifest_audit_{tag}.json", "w"), indent=1)

    req = requested_counts(plan_rows, camps)
    s = summarize(manifest, req)
    s.to_csv(an / f"summary_by_campaign_system_{tag}.csv", index=False)
    write_diagnostic_tables(s, tb / f"E1_diagnostic_{tag}.csv", tb / f"E1_diagnostic_{tag}.tex",
                            f"{PLAN_ID} chemical outcomes and generation failures per model and chemical system ({tag}).", f"tab:e1-diagnostic-{tag}")
    t = fidelity_table(s, manifest, args.campaign_a, args.campaign_b, n_boot=args.n_boot)
    write_fidelity_tables(t, tb / f"E1_fidelity_{tag}.csv", tb / f"E1_fidelity_{tag}.tex", args.name_a, args.name_b,
                          f"Exact chemical-system fidelity (95\\% Wilson intervals; difference: Newcombe) for {args.name_b} versus {args.name_a} ({tag} campaigns).", f"tab:e1-fidelity-{tag}")

    ep = element_presence(manifest)
    ep.to_csv(an / f"element_presence_{tag}.csv", index=False)
    omitted_elements(manifest).to_csv(an / f"omitted_elements_{tag}.csv", index=False)
    comps, fracs, nat, nel = composition_diagnostics(manifest)
    comps.to_csv(an / f"distinct_compositions_{tag}.csv", index=False)
    fracs.to_csv(an / f"atomic_fractions_{tag}.csv", index=False)
    nat.to_csv(an / f"num_atoms_hist_{tag}.csv", index=False)
    nel.to_csv(an / f"num_distinct_elements_hist_{tag}.csv", index=False)

    prov = provenance_summary(Path(args.results_root), camps)
    prov["audit"] = {k: audit[k] if not isinstance(audit[k], list) else len(audit[k]) for k in ("n_rows", "n_expected", "duplicates", "missing", "unexpected")}
    json.dump(prov, open(an / f"execution_summary_{tag}.json", "w"), indent=1)
    print(s[["campaign", "system", "n_requested", "n_generated", "n_generation_failures", "n_not_completed", "n_chemically_evaluable", "n_exact", "exact_rate"]].to_string())
    print(t[["system", "rate_a_pct", "rate_b_pct", "diff_pp"]].to_string())
    print("audit:", prov["audit"])


if __name__ == "__main__":
    main()
