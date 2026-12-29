#!/usr/bin/env python
"""Audit and compare the corrected-v1 E1, E2 and E3 MLIP/DFT outputs."""
from __future__ import annotations

import glob
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
E1 = REPO / "experiments" / "E1_chemical_fidelity"
E2 = REPO / "experiments" / "E2_near_equilibrium"
E3 = REPO / "experiments" / "E3_force_validation"
OUT = E3 / "corrected_v1"
ANALYSIS = OUT / "analysis"
TARGETS = {
    "C3low_chemforcegen_nomask": 0.01,
    "C3f010_chemforcegen_nomask": 0.1,
    "C3f050_chemforcegen_nomask": 0.5,
    "C3f100_chemforcegen_nomask": 1.0,
    "C3f200_chemforcegen_nomask": 2.0,
}
def _contacts(args: tuple[Path, str]) -> list[tuple[str, float]]:
    path, root = args
    import ase.io
    from ase.data import covalent_radii
    from ase.neighborlist import neighbor_list

    rows = []
    for atoms in ase.io.read(Path(root) / path, index=":", format="extxyz"):
        i, j, d = neighbor_list("ijd", atoms, 6.0)
        if len(d):
            ratio = float((d / (covalent_radii[atoms.numbers[i]] + covalent_radii[atoms.numbers[j]])).min())
        else:
            ratio = float("inf")
        rows.append((atoms.info["sample_id"], ratio))
    return rows


def read_mlip() -> pd.DataFrame:
    files = sorted((OUT / "results" / "mlip").glob("*/*/*/*.csv"))
    if not files:
        raise RuntimeError("no corrected-v1 MLIP result files")
    data = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    if data.duplicated(["sample_id", "model"]).any():
        raise RuntimeError("duplicate MLIP results")
    return data


def summarize_e3_force(e3: pd.DataFrame, ensemble: pd.DataFrame) -> pd.DataFrame:
    requested = e3[e3.campaign.isin(TARGETS)].copy()
    requested["target_force_rms"] = requested.campaign.map(TARGETS)
    evaluated = requested.merge(
        ensemble[["sample_id", "force_rms"]], on="sample_id", how="left",
        validate="one_to_one",
    )
    valid = np.isfinite(evaluated.force_rms)
    evaluated["log_error"] = np.nan
    evaluated.loc[valid, "log_error"] = np.log10(
        evaluated.loc[valid, "force_rms"] / evaluated.loc[valid, "target_force_rms"]
    ).abs()
    evaluated["within_2x"] = valid & (evaluated.log_error <= np.log10(2))
    return evaluated.groupby(["target_force_rms", "campaign", "system_id"]).agg(
        n=("sample_id", "size"),
        n_evaluated=("force_rms", "count"),
        median_force=("force_rms", "median"),
        median_log_error=("log_error", "median"),
        within_2x=("within_2x", "mean"),
        not_evaluable=("force_rms", lambda x: int(x.isna().sum())),
    ).reset_index()


def compare_mlip(data: pd.DataFrame, e1: pd.DataFrame, e3: pd.DataFrame) -> None:
    expected_models = {
        "mace-mp-0-small", "mace-mp-0-medium", "mace-mp-0-large",
        "mace-mp-0b-small", "mace-mp-0b-medium", "mace-mp-0b2-small",
        "mace-mp-0b2-medium", "mace-mp-0b2-large", "mace-mp-0b3-medium",
        "mace-mpa-0-medium", "mace-omat-0-small", "mace-omat-0-medium",
        "mace-matpes-pbe-0", "mace-matpes-r2scan-0", "mace-mh-0-omat",
        "mace-mh-1-omat", "uma-s-1p1-omat", "uma-s-1p2-omat",
        "uma-s-1p2p1-omat", "uma-m-1p1-omat",
    }
    expected = set(e1.sample_id) | set(e3.sample_id)
    if set(data.model) != expected_models or set(data.sample_id) != expected:
        raise RuntimeError("MLIP model/sample coverage is incomplete")
    counts = data.groupby("sample_id").size()
    if not (counts == len(expected_models)).all():
        raise RuntimeError("not every sample has every MLIP result")

    finite = pd.to_numeric(data.finite, errors="coerce").fillna(0).astype(bool)
    ok = data[(data.status == "ok") & finite]
    ensemble = ok.groupby(["sample_id", "campaign", "system_id", "chemical_outcome"]).force_rms.median().reset_index()
    ensemble.to_csv(ANALYSIS / "mlip_ensemble_force_rms.csv", index=False)

    e3_summary = summarize_e3_force(e3, ensemble)
    e3_summary.to_csv(ANALYSIS / "e3_force_summary.csv", index=False)

    e1_summary = e1.groupby(["campaign", "system_id"]).agg(
        n=("sample_id", "size"), exact=("chemical_outcome", lambda x: (x == "exact").mean()),
        failures=("generation_status", lambda x: (x != "success").sum()),
    ).reset_index()
    e1_summary.to_csv(ANALYSIS / "e1_chemistry_summary.csv", index=False)

    no_force = ensemble[ensemble.campaign == "C2b_chemforcegen_nomask"]
    low = ensemble[ensemble.campaign == "C3low_chemforcegen_nomask"]
    no_force.to_csv(ANALYSIS / "e2_no_force.csv", index=False)
    low.to_csv(ANALYSIS / "e2_low_force.csv", index=False)
    (ANALYSIS / "mlip_audit.json").write_text(
        json.dumps(
            {
                "rows": len(data),
                "models": len(expected_models),
                "samples": len(expected),
                "ok": len(ok),
                "errors": int((data.status != "ok").sum()),
                "force_targets": {
                    str(t): {
                        "within_2x": float(np.average(
                            e3_summary[e3_summary.target_force_rms == t].within_2x,
                            weights=e3_summary[e3_summary.target_force_rms == t].n,
                        ))
                    }
                    for t in sorted(TARGETS.values())
                },
            },
            indent=2,
        )
        + "\n"
    )


def compare_contacts(e1: pd.DataFrame, e3: pd.DataFrame) -> None:
    frames = []
    for table, root in ((e1, E1), (e3, E3)):
        paths = sorted(set(table.loc[table.structure_frame.ge(0), "structure_path"].dropna()))
        with ProcessPoolExecutor(16) as pool:
            rows = [row for part in pool.map(_contacts, [(path, str(root)) for path in paths]) for row in part]
        frames.append(pd.DataFrame(rows, columns=["sample_id", "dmin_over_radii"]))
    contacts = pd.concat(frames).merge(pd.concat([e1, e3])[["sample_id", "campaign", "system_id"]], on="sample_id")
    contacts.to_csv(ANALYSIS / "contact_descriptors.csv", index=False)
    summary = contacts.groupby(["campaign", "system_id"]).agg(
        median=("dmin_over_radii", "median"),
        below_0_6=("dmin_over_radii", lambda x: (x < 0.6).mean()),
        below_0_8=("dmin_over_radii", lambda x: (x < 0.8).mean()),
    ).reset_index()
    summary.to_csv(ANALYSIS / "contact_summary.csv", index=False)


def main() -> None:
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    e1 = pd.read_csv(E1 / "analysis_corrected_v1" / "sample_manifest.csv")
    e3 = pd.read_csv(E3 / "analysis_corrected_v1" / "sample_manifest.csv")
    compare_mlip(read_mlip(), e1, e3)
    compare_contacts(e1, e3)
    subprocess.run(
        [
            sys.executable,
            str(E2 / "scripts" / "collect_dft.py"),
            "--dft-root",
            str(OUT / "results" / "dft_omat24"),
            "--mlip-root",
            str(OUT / "results" / "mlip"),
            "--out",
            str(ANALYSIS / "dft"),
        ],
        check=True,
    )
    print("corrected-v1 E1/E2/E3 analysis complete")


if __name__ == "__main__":
    main()
