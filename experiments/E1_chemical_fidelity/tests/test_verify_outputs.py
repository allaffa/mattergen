import json
import subprocess
import sys
from pathlib import Path

import ase
import ase.io
import numpy as np
import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_outputs.py"


def _write(tmp: Path, raw_cell, xyz_cell):
    frac = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    np.savez(tmp / "raw.npz", sample_ids=np.array(["S-0"]), num_atoms=np.array([2]), atomic_numbers=np.array([14, 6]),
             frac_coords=frac, cell=np.asarray(raw_cell, dtype=float)[None])
    a = ase.Atoms(numbers=[14, 6], scaled_positions=frac, cell=xyz_cell, pbc=True)
    a.info["sample_id"] = "S-0"
    ase.io.write(tmp / "s.extxyz", [a], format="extxyz")
    pd.DataFrame([{"sample_id": "S-0", "generation_status": "success", "structural_valid": True, "structure_path": "s.extxyz",
                   "structure_frame": 0, "raw_path": "raw.npz", "raw_index": 0}]).to_csv(tmp / "m.csv", index=False)
    r = subprocess.run([sys.executable, str(SCRIPT), "--manifest", str(tmp / "m.csv"), "--root", str(tmp), "--out", str(tmp / "o.json")],
                       capture_output=True, text=True)
    return r.returncode, json.load(open(tmp / "o.json"))


def test_equal_volume_but_different_lattice_is_flagged(tmp_path):
    rc, rep = _write(tmp_path, np.diag([4.0, 4.0, 4.0]), np.diag([8.0, 2.0, 4.0]))
    assert rc == 1 and "cell metric (lengths/angles) differs" in rep["problems"][0]["problems"]


def test_rigidly_rotated_lattice_passes(tmp_path):
    c = np.array([[4.0, 0.0, 0.0], [1.0, 5.0, 0.0], [0.5, 0.7, 6.0]])
    th = 0.7
    rot = np.array([[np.cos(th), -np.sin(th), 0.0], [np.sin(th), np.cos(th), 0.0], [0.0, 0.0, 1.0]])
    rc, rep = _write(tmp_path, c, c @ rot.T)
    assert rc == 0 and rep["n_ok"] == 1
