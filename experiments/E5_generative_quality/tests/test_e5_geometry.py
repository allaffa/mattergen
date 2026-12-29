import sys
from pathlib import Path

import numpy as np
import pandas as pd
from ase import Atoms
import ase.io

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "E4_joint_physical_conditioning" / "scripts"))
from common import periodic_descriptor  # noqa: E402
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
from analyze_e5 import (  # noqa: E402
    _same_structure,
    cross_campaign_duplicates,
    matching_groups,
    novelty,
)


def test_periodic_minimum_distance_crosses_boundary():
    a = Atoms("H2", scaled_positions=[[0.02, 0.0, 0.0], [0.98, 0.0, 0.0]], cell=[5, 5, 5], pbc=True)
    _, meta = periodic_descriptor(a)
    assert np.isclose(meta["dmin"], 0.2, atol=0.03)
    assert meta["dmin_over_radii"] < 1


def test_descriptor_is_translation_and_atom_permutation_invariant():
    a = Atoms("HHe", scaled_positions=[[0.2, 0.1, 0.3], [0.7, 0.8, 0.6]], cell=[6, 6, 6], pbc=True)
    b = a.copy()
    b.positions += b.cell[0] * 0.13
    b.wrap()
    c = b[[1, 0]]
    x, _ = periodic_descriptor(a)
    y, _ = periodic_descriptor(b)
    z, _ = periodic_descriptor(c)
    assert np.allclose(x, y, atol=1e-10)
    assert np.allclose(x, z, atol=1e-10)


def test_different_lattice_changes_fingerprint():
    a = Atoms("H", scaled_positions=[[0, 0, 0]], cell=[4, 4, 4], pbc=True)
    b = a.copy()
    b.set_cell([5, 4, 4], scale_atoms=True)
    x, _ = periodic_descriptor(a)
    y, _ = periodic_descriptor(b)
    assert np.linalg.norm(x - y) > 0.1


def test_descriptor_handles_no_neighbors():
    a = Atoms("H2", scaled_positions=[[0.1, 0.1, 0.1], [0.9, 0.9, 0.9]], cell=[100, 100, 100], pbc=True)
    x, meta = periodic_descriptor(a)
    assert np.isfinite(x).all()
    assert meta["coordination_mean"] == 0
    assert meta["element_coordination"] == '{"1": 0.0}'


def test_periodic_translation_and_atom_permutation_match():
    a = Atoms("HHe", scaled_positions=[[0.2, 0.1, 0.3], [0.7, 0.8, 0.6]], cell=[6, 6, 6], pbc=True)
    b = a.copy()
    b.positions += np.array([1.0, 0.0, 0.0])
    b.wrap()
    b = b[[1, 0]]
    assert _same_structure(a, b)


def test_chemically_distinct_structures_do_not_match():
    a = Atoms("H2", scaled_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], cell=[4, 4, 4], pbc=True)
    b = Atoms("HeH", scaled_positions=a.get_scaled_positions(), cell=a.cell, pbc=True)
    assert not _same_structure(a, b)


def test_different_lattice_is_not_an_exact_match():
    a = Atoms("H2", scaled_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], cell=[4, 4, 4], pbc=True)
    b = a.copy()
    b.set_cell([5.5, 4, 4], scale_atoms=True)
    assert not _same_structure(a, b)


def test_novelty_exactly_searches_compatible_reference_group(tmp_path):
    a = Atoms("HHe", scaled_positions=[[0.2, 0.2, 0.2], [0.7, 0.7, 0.7]], cell=[6, 6, 6], pbc=True)
    b = a[[1, 0]]
    path = tmp_path / "structures.extxyz"
    ase.io.write(path, [a, b])
    table = pd.DataFrame([
        {"sample_id": "ref", "campaign": "C1b_mattergen_nomask", "system_id": "M1", "chem_key": "H-He",
         "force_target": np.nan, "reduced_formula": "HHe", "num_atoms": 2,
         "root": str(tmp_path), "structure_path": path.name, "structure_frame": 0},
        {"sample_id": "query", "campaign": "C4f001_force_only", "system_id": "H-He", "chem_key": "H-He",
         "force_target": 0.01, "reduced_formula": "HHe", "num_atoms": 2,
         "root": str(tmp_path), "structure_path": path.name, "structure_frame": 1},
    ])
    result = novelty(table, np.zeros((2, 3)))
    assert (result.n_searched == 1).all()
    assert (result.n_matched_reference == 1).all()
    assert (result.novelty == 0).all()


def test_exact_duplicate_census_counts_within_and_across_campaigns(tmp_path):
    a = Atoms("HHe", scaled_positions=[[0.2, 0.1, 0.3], [0.7, 0.8, 0.6]], cell=[6, 6, 6], pbc=True)
    path = tmp_path / "duplicates.extxyz"
    ase.io.write(path, [a, a.copy()])
    table = pd.DataFrame([
        {"sample_id": "a", "campaign": "one", "system_id": "M1", "chem_key": "H-He", "reduced_formula": "HHe",
         "num_atoms": 2, "root": str(tmp_path), "structure_path": path.name, "structure_frame": 0},
        {"sample_id": "b", "campaign": "two", "system_id": "M1", "chem_key": "H-He", "reduced_formula": "HHe",
         "num_atoms": 2, "root": str(tmp_path), "structure_path": path.name, "structure_frame": 1},
    ])
    within = matching_groups(table.iloc[:1], np.zeros((1, 3)))
    assert within.distinct.sum() == 1
    cross = cross_campaign_duplicates(table, np.zeros((2, 3)))
    assert int(cross.n_shared_structures.sum()) == 1


def test_cross_campaign_overlap_counts_every_pair(tmp_path):
    a = Atoms("HHe", scaled_positions=[[0.2, 0.1, 0.3], [0.7, 0.8, 0.6]], cell=[6, 6, 6], pbc=True)
    path = tmp_path / "triple.extxyz"
    ase.io.write(path, [a, a.copy(), a.copy()])
    table = pd.DataFrame([
        {"sample_id": c, "campaign": c, "system_id": "M1", "chem_key": "H-He", "reduced_formula": "HHe",
         "num_atoms": 2, "root": str(tmp_path), "structure_path": path.name, "structure_frame": i}
        for i, c in enumerate("ABC")
    ])
    cross = cross_campaign_duplicates(table, np.zeros((3, 3)))
    pairs = set(zip(cross.campaign_a, cross.campaign_b))
    assert pairs == {("A", "B"), ("A", "C"), ("B", "C")}
    assert (cross.n_shared_structures == 1).all()
    assert (cross.n_cross_pairs == 1).all()
    assert (cross.n_a_with_match == 1).all() and (cross.n_b_with_match == 1).all()
