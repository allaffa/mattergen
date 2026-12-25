#!/usr/bin/env python
"""DFT subset of the four new E3 force targets, drawn exactly as in E2 (same rule, seed and size per cell).

Writes configs/dft_subset.csv. The 0.01 eV/A target already has DFT results in E2 (campaign C3low)."""
from __future__ import annotations

import sys
from pathlib import Path

E3_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E3_ROOT.parent / "E2_near_equilibrium" / "scripts"))
import make_dft_subset as e2  # noqa: E402

e2.SOURCES = {
    f"C3f{target}_chemforcegen_nomask": (E3_ROOT / "analysis" / f"sample_manifest_force_{tag}.csv", E3_ROOT)
    for tag, targets in (("010_050", ("010", "050")), ("100_200", ("100", "200")))
    for target in targets
}

if __name__ == "__main__":
    if "--out" not in sys.argv:
        sys.argv += ["--out", str(E3_ROOT / "configs" / "dft_subset.csv")]
    e2.main()
