#!/usr/bin/env python
"""Aggregate 20-model C4 MLIP results using the E3 ensemble policy."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
E4 = ROOT / "mlip_validation"
OUT = E4


def main() -> None:
    files = sorted(E4.glob("*/*/*/*.csv"))
    expected = 400
    if len(files) != expected:
        raise RuntimeError(f"incomplete C4 MLIP outputs: {len(files)}/{expected} files")
    data = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    models = data.model.unique()
    if len(models) != 20 or len(data) != 50000:
        raise RuntimeError(f"coverage mismatch: rows={len(data)}, models={len(models)}")
    finite = pd.to_numeric(data.finite, errors="coerce").fillna(0).astype(bool)
    ok = data[(data.status == "ok") & finite]
    ensemble = (
        ok.groupby(["sample_id", "campaign", "system_id", "chemical_outcome"])
        .force_rms.median()
        .reset_index()
        .assign(model="ensemble-median")
    )
    if set(ensemble.campaign) != {
        "C4f001_force_only", "C4f010_force_only", "C4f050_force_only",
        "C4f100_force_only", "C4f200_force_only",
    }:
        raise RuntimeError("unexpected C4 campaigns")
    ensemble.to_csv(OUT / "mlip_ensemble_force_rms.csv", index=False)
    counts = data.groupby("sample_id").size()
    if not (counts == 20).all():
        raise RuntimeError("not every C4 sample has every MLIP result")
    (OUT / "audit.json").write_text(json.dumps({
        "rows": len(data), "files": len(files), "models": len(models),
        "samples": data.sample_id.nunique(), "errors": int((data.status != "ok").sum()),
    }, indent=2) + "\n")
    print("C4 ensemble", len(ensemble), "samples")


if __name__ == "__main__":
    main()
