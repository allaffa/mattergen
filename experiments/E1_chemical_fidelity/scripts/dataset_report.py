#!/usr/bin/env python
"""Summarise the cached OMat24 chemical-system statistics (dataset_statistics/omat24_chemsys_stats.json)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e1lib.chem import SYSTEMS  # noqa: E402
from scan_omat24 import quantiles_from_hist  # noqa: E402

E1_ROOT = Path(__file__).resolve().parents[1]


def merged(stats, sid, key):
    h: dict[int, int] = {}
    for sp in stats["splits"].values():
        for k, v in sp["systems"].get(sid, {}).get(key, {}).items():
            h[int(k)] = h.get(int(k), 0) + int(v)
    arr = [0] * (max(h) + 1 if h else 1)
    for k, v in h.items():
        arr[k] = v
    return quantiles_from_hist(arr)


def main():
    d = E1_ROOT / "dataset_statistics"
    stats = json.load(open(d / "omat24_chemsys_stats.json"))
    rows = []
    for sid, spec in SYSTEMS.items():
        tr, va = (stats["splits"][s]["systems"].get(sid, {}) for s in ("train", "val"))
        q = merged(stats, sid, "natoms_exact_hist")
        qs = merged(stats, sid, "natoms_superset_hist")
        row = {
            "system_id": sid, "system": spec["label"],
            "n_train_exact": tr.get("n_exact", 0), "n_val_exact": va.get("n_exact", 0),
            "n_train_superset": tr.get("n_superset", 0), "n_val_superset": va.get("n_superset", 0),
            "n_distinct_compositions_train": tr.get("n_distinct_compositions_exact", 0),
            "n_distinct_compositions_val": va.get("n_distinct_compositions_exact", 0),
            "exact_system_in_training_data": tr.get("n_exact", 0) > 0,
            "natoms_exact_min": q and q["min"], "natoms_exact_q05": q and q["quantiles"]["0.05"], "natoms_exact_q25": q and q["quantiles"]["0.25"],
            "natoms_exact_median": q and q["median"], "natoms_exact_q75": q and q["quantiles"]["0.75"], "natoms_exact_q95": q and q["quantiles"]["0.95"],
            "natoms_exact_max": q and q["max"],
            "natoms_superset_median": qs and qs["median"],
            "train_fraction_ppm": 1e6 * tr.get("n_exact", 0) / stats["splits"]["train"]["n_structures_total"],
            "role": "absent from OMat24: chemical-generalization test" if tr.get("n_exact", 0) == 0 else "present (exact system in training data)",
        }
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(d / "omat24_chemsys_summary.csv", index=False)
    glob = stats["global_natoms_summary"]
    (d / "omat24_chemsys_summary.md").write_text(
        "# OMat24 coverage of the E1 chemical systems\n\n"
        f"Source: `{stats['data_path']}`; splits scanned completely: train {stats['splits']['train']['n_structures_total']:,}, val {stats['splits']['val']['n_structures_total']:,} configurations. "
        "Only `natoms` and `atomic_numbers` were read. 'exact' = element set equals the system; 'superset' = contains all requested elements (plus possibly others).\n\n"
        + df.to_markdown(index=False)
        + "\n\nGlobal atom-count summary (train): " + json.dumps(glob["train"]) + "\n"
    )
    print(df.to_string())


if __name__ == "__main__":
    main()
