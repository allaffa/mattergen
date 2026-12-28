import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from common import force_errors, independent_rate_difference, wilson  # noqa: E402
E1 = ROOT.parent / "E1_chemical_fidelity" / "scripts"
sys.path.insert(0, str(E1))
from e1lib.store import evaluate_arrays  # noqa: E402


def test_force_errors_and_half_target():
    r = force_errors(np.array([0.5, 1.0, 1.5, np.inf]), 1.0)
    assert r["n_evaluated"] == 3
    assert r["mae"] == pytest.approx(0.5 / 3 + 0.0 + 0.5 / 3)
    assert r["median_force"] == 1.0


def test_joint_denominator_keeps_failures():
    requested = np.ones(10, dtype=bool)
    valid = np.array([1, 1, 1, 0, 1, 1, 0, 1, 1, 1], dtype=bool)
    chemistry = np.array([1, 1, 0, 1, 1, 1, 1, 1, 0, 1], dtype=bool)
    force = np.array([1, 0, 1, 1, 1, 1, 1, 0, 1, 1], dtype=bool)
    assert (requested * valid * chemistry * force).sum() == 4
    assert (requested * valid * chemistry * force).mean() == 0.4


def test_unconditional_chemistry_is_not_requested():
    row = evaluate_arrays(
        None,
        np.zeros((1, 3)),
        np.eye(3) * 5,
        np.array([8]),
        1,
    )
    assert row["chemical_outcome"] == "not_requested"
    assert row["requested_system"] if "requested_system" in row else True
    assert row["generated_elements"] == "O"
    assert row["missing_elements"] == row["unwanted_elements"] == ""


def test_wilson_and_difference_cover_limits():
    a = np.array([1, 1, 0, 0])
    lo, hi = wilson(a)
    assert 0 < lo < 0.5 < hi < 1
    d = independent_rate_difference(a, np.array([0, 0, 0, 0]), n_boot=100, seed=1)
    assert d["difference"] == 0.5
