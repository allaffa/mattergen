import numpy as np

from e1lib import structural as S

CELL = np.diag([4.0, 4.0, 4.0])
POS = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])


def test_valid_structure():
    assert S.check_structure(POS, CELL, [3, 8], 2) == (True, [])


def test_non_finite_coordinates_and_lattice():
    bad = POS.copy()
    bad[0, 0] = np.nan
    assert S.NON_FINITE_COORDS in S.check_structure(bad, CELL, [3, 8], 2)[1]
    badc = CELL.copy()
    badc[1, 1] = np.inf
    assert S.NON_FINITE_LATTICE in S.check_structure(POS, badc, [3, 8], 2)[1]


def test_cell_volume_must_be_positive_and_handedness_is_irrelevant():
    flat = np.diag([4.0, 4.0, 0.0])
    assert S.NON_POSITIVE_VOLUME in S.check_structure(POS, flat, [3, 8], 2)[1]
    left_handed = np.diag([4.0, 4.0, -4.0])
    assert S.check_structure(POS, left_handed, [3, 8], 2)[0]


def test_atomic_numbers_and_counts():
    assert S.INVALID_ATOMIC_NUMBERS in S.check_structure(POS, CELL, [3, 0], 2)[1]
    assert S.INVALID_ATOMIC_NUMBERS in S.check_structure(POS, CELL, [3, 101], 2)[1]
    assert S.ATOM_COUNT_MISMATCH in S.check_structure(POS, CELL, [3, 8, 8], 2)[1]
    assert S.ATOM_COUNT_MISMATCH in S.check_structure(POS, CELL, [3, 8], 3)[1]
