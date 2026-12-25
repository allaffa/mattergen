#!/usr/bin/env python
"""Collect the OMat24-settings DFT set (results/dft_omat24) of all five targets into analysis/.

The four new targets go through E2's collect_dft.py with the per-model MLIP results. The 0.01 eV/A structures come from E2,
whose per-model MLIP results are not kept here, so only their saved 20-model ensemble median is compared with DFT.
In mlip_vs_dft.csv the ensemble row therefore covers five targets and the single-model rows four (column n)."""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

E3_ROOT = Path(__file__).resolve().parents[1]
E2_ROOT = E3_ROOT.parent / "E2_near_equilibrium"
sys.path.insert(0, str(E2_ROOT / "scripts"))
from collect_dft import parse, summarize_pairs  # noqa: E402

LOW = "C3low_chemforcegen_nomask"


def main() -> None:
    out, root = E3_ROOT / "analysis", E3_ROOT / "results" / "dft_omat24"
    with tempfile.TemporaryDirectory() as view:
        for campaign in sorted(root.glob("C3f*")):
            (Path(view) / campaign.name).symlink_to(campaign)
        subprocess.run([sys.executable, str(E2_ROOT / "scripts" / "collect_dft.py"), "--dft-root", view,
                        "--mlip-root", str(E3_ROOT / "results" / "mlip"), "--out", str(out)], check=True)
    low = pd.DataFrame([parse(p.parent) for p in sorted((root / LOW).glob("*/*/meta.json"))])
    if low.empty:
        return
    print(LOW, low.dft_status.value_counts().to_dict())
    results = pd.read_csv(out / "dft_results.csv")
    pd.concat([results, low], ignore_index=True).to_csv(out / "dft_results.csv", index=False)
    ensemble = pd.read_csv(E2_ROOT / "analysis" / "mlip_ensemble_force_rms.csv").set_index("sample_id").force_rms
    ok = low[low.dft_status == "ok"]
    pairs = ok[["sample_id", "campaign", "system_id", "dft_force_rms", "dft_energy_per_atom"]].assign(
        model="ensemble-median", force_rms=ok.sample_id.map(ensemble))
    assert pairs.force_rms.notna().all()
    pairs = pd.concat([pd.read_csv(out / "mlip_vs_dft_pairs.csv"), pairs], ignore_index=True)
    pairs.to_csv(out / "mlip_vs_dft_pairs.csv", index=False)
    summarize_pairs(pairs).to_csv(out / "mlip_vs_dft.csv", index=False)


if __name__ == "__main__":
    main()
