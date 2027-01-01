from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ase import Atoms
from pymatgen.io.ase import AseAtomsAdaptor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_e5_matching_sensitivity import (  # noqa: E402
    _build_tasks,
    _setting_hash,
    _load_config,
    _summaries,
    _validate_outputs,
    build_matcher,
)

TOLERANCES = (
    {"name": "tight", "ltol": 0.05, "stol": 0.10, "angle_tol": 2.0},
    {"name": "default", "ltol": 0.10, "stol": 0.20, "angle_tol": 5.0},
    {"name": "loose", "ltol": 0.20, "stol": 0.30, "angle_tol": 10.0},
)


def _structure(atoms: Atoms):
    return AseAtomsAdaptor.get_structure(atoms)


@pytest.fixture
def cell() -> Atoms:
    return Atoms(
        "HHeLi",
        scaled_positions=[[0.11, 0.13, 0.17], [0.63, 0.22, 0.71], [0.31, 0.78, 0.44]],
        cell=[[5.1, 0.2, 0.3], [0.4, 6.3, 0.1], [0.2, 0.5, 4.8]],
        pbc=True,
    )


@pytest.mark.parametrize("scale", [True, False])
@pytest.mark.parametrize("tolerance", TOLERANCES, ids=lambda t: t["name"])
def test_equivalent_periodic_representations_match(scale, tolerance, cell):
    matcher = build_matcher(scale, tolerance)
    translated = cell.copy()
    translated.positions += np.array([1.7, -0.8, 2.1])
    translated.wrap()
    permuted = translated[[2, 0, 1]]
    basis = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]], dtype=int)
    rebased = cell.copy()
    rebased.set_cell(basis @ rebased.cell, scale_atoms=False)
    rebased.set_scaled_positions(cell.get_scaled_positions() @ np.linalg.inv(basis))
    angle = 0.37
    rotation = np.array([
        [np.cos(angle), -np.sin(angle), 0],
        [np.sin(angle), np.cos(angle), 0],
        [0, 0, 1],
    ])
    rotated = Atoms(cell.symbols, cell=cell.cell @ rotation.T, positions=cell.positions @ rotation.T, pbc=True)
    reference = _structure(cell)
    assert matcher.fit(reference, _structure(permuted))
    assert matcher.fit(reference, _structure(rebased))
    assert matcher.fit(reference, _structure(rotated))


@pytest.mark.parametrize("scale", [True, False])
@pytest.mark.parametrize("tolerance", TOLERANCES, ids=lambda t: t["name"])
def test_species_changes_do_not_match(scale, tolerance, cell):
    changed = cell.copy()
    changed.set_chemical_symbols(["He", "He", "Li"])
    assert not build_matcher(scale, tolerance).fit(_structure(cell), _structure(changed))


@pytest.mark.parametrize("scale", [True, False])
@pytest.mark.parametrize("tolerance", TOLERANCES, ids=lambda t: t["name"])
def test_uniform_dilation_respects_volume_normalization(scale, tolerance, cell):
    changed = cell.copy()
    changed.set_cell(1.5 * changed.cell, scale_atoms=True)
    assert bool(build_matcher(scale, tolerance).fit(_structure(cell), _structure(changed))) == scale


@pytest.mark.parametrize("scale", [True, False])
@pytest.mark.parametrize("tolerance", TOLERANCES, ids=lambda t: t["name"])
def test_nonuniform_strain_is_not_uniform_volume_change(scale, tolerance, cell):
    changed = cell.copy()
    changed.set_cell(np.diag([1.6, 1.0, 1.0]) @ changed.cell, scale_atoms=True)
    assert not build_matcher(scale, tolerance).fit(_structure(cell), _structure(changed))


@pytest.mark.parametrize("scale", [True, False])
@pytest.mark.parametrize("tolerance", TOLERANCES, ids=lambda t: t["name"])
def test_local_displacement_sensitivity_is_finite(scale, tolerance, cell):
    small = cell.copy()
    small.positions[0] += np.array([0.01, 0.01, 0.01])
    large = cell.copy()
    large.positions[0] += np.array([0.8, 0.7, 0.6])
    assert isinstance(build_matcher(scale, tolerance).fit(_structure(cell), _structure(small)), (bool, np.bool_))
    assert bool(build_matcher(scale, tolerance).fit(_structure(cell), _structure(large))) == (
        tolerance["name"] == "loose"
    )


def test_matcher_uses_original_atom_count_grouping():
    matcher = build_matcher(False, TOLERANCES[1])
    a = Atoms("H2", scaled_positions=[[0.1, 0.1, 0.1], [0.7, 0.7, 0.7]], cell=[5, 5, 5], pbc=True)
    b = Atoms("H3", scaled_positions=[[0.1, 0.1, 0.1], [0.7, 0.7, 0.7], [0.4, 0.4, 0.4]], cell=[5, 5, 5], pbc=True)
    assert not matcher.fit(_structure(a), _structure(b))


def test_setting_hash_changes_with_scale_tolerance_and_input_manifest():
    config = _load_config()
    inputs = {
        "manifest_digest": "a", "ordered_ids_digest": "b", "structure_set_digest": "c",
        "checkpoint_set_digest": "d", "requested_rows": 1, "valid_rows": 1,
        "invalid_sample_ids": {},
    }
    _, base = _setting_hash(config, True, TOLERANCES[1], inputs)
    assert _setting_hash(config, False, TOLERANCES[1], inputs)[1] != base
    assert _setting_hash(config, True, TOLERANCES[0], inputs)[1] != base
    changed = dict(inputs, manifest_digest="changed")
    assert _setting_hash(config, True, TOLERANCES[1], changed)[1] != base


def test_build_tasks_marks_zero_reference_groups_unsearchable():
    table = pd.DataFrame([
        {"campaign": "C1b_mattergen_nomask", "system_id": "M1", "force_target": np.nan,
         "chem_key": "H-He", "reduced_formula": "HHe", "num_atoms": 2},
        {"campaign": "C4f001_force_only", "system_id": "Ag-Zn", "force_target": 0.01,
         "chem_key": "Ag-Zn", "reduced_formula": "AgZn", "num_atoms": 2},
    ])
    _, novelty = _build_tasks(table, pilot=False)
    assert novelty[0]["query_indices"] == [1]
    assert novelty[0]["reference_indices"] == []


def test_output_reconciliation_catches_missing_rows():
    matching = pd.DataFrame([{"valid": 2, "distinct": 1, "duplicates": 1}])
    novelty = pd.DataFrame([{"queries": 2, "searched": 1, "matched": 0, "unmatched": 1, "unsearchable": 1}])
    samples = pd.DataFrame([{"sample_id": "a"}, {"sample_id": "a"}])
    novelty_samples = pd.DataFrame([{"group_id": "g", "sample_id": "a"}])
    with pytest.raises(RuntimeError, match="one-to-one"):
        _validate_outputs(matching, novelty, samples, novelty_samples)


def test_summaries_preserve_novelty_groups_without_matching_rows():
    matching = pd.DataFrame([{
        "campaign": "C1b_mattergen_nomask", "system_id": "M1", "force_target": np.nan,
        "scale": True, "tolerance": "default", "valid": 1, "distinct": 1,
        "duplicates": 0, "singleton_group": True, "elapsed_seconds": 1.0,
        "pair_comparisons": 0, "group_id": "u", "reduced_formula": "HHe",
        "num_atoms": 2,
    }])
    novelty = pd.DataFrame([{
        "campaign": "C4f001_force_only", "system_id": "Ag-Zn", "force_target": 0.01,
        "scale": True, "tolerance": "default", "queries": 15, "searched": 10,
        "matched": 0, "unmatched": 10, "unsearchable": 5,
        "pair_comparisons": 0, "elapsed_seconds": 1.0,
    }])
    campaign, system, _, _ = _summaries(matching, novelty)
    row = campaign[campaign.campaign == "C4f001_force_only"].iloc[0]
    system_row = system[system.campaign == "C4f001_force_only"].iloc[0]
    assert system_row.queries == 15
    assert system_row.searched == 10
    assert row.queries == 15
    assert row.searched == 10
    assert row.unsearchable == 5
    assert row.coverage == 10 / 15
