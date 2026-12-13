"""Inexpensive structural sanity checks on raw generated arrays (no modification of geometries)."""
from __future__ import annotations

import numpy as np

from .chem import MAX_VALID_Z

MIN_VOLUME_A3 = 1e-6

NON_FINITE_COORDS = "non_finite_coords"
NON_FINITE_LATTICE = "non_finite_lattice"
NON_POSITIVE_VOLUME = "non_positive_volume"
INVALID_ATOMIC_NUMBERS = "invalid_atomic_numbers"
ATOM_COUNT_MISMATCH = "atom_count_mismatch"


def check_structure(frac_coords, cell, atomic_numbers, num_atoms: int | None = None) -> tuple[bool, list[str]]:
    """Return (valid, issues) for one configuration.

    frac_coords: (n, 3); cell: (3, 3) lattice rows; atomic_numbers: (n,); num_atoms: declared atom count.
    Cell volume is |det(cell)|, so lattice handedness is irrelevant.
    """
    issues: list[str] = []
    pos = np.asarray(frac_coords, dtype=np.float64)
    lat = np.asarray(cell, dtype=np.float64)
    z = np.asarray(atomic_numbers).reshape(-1)

    if pos.ndim != 2 or pos.shape[1] != 3 or pos.shape[0] != z.shape[0] or (num_atoms is not None and int(num_atoms) != z.shape[0]):
        issues.append(ATOM_COUNT_MISMATCH)
    if not np.all(np.isfinite(pos)):
        issues.append(NON_FINITE_COORDS)
    if lat.shape != (3, 3) or not np.all(np.isfinite(lat)):
        issues.append(NON_FINITE_LATTICE)
    else:
        vol = abs(float(np.linalg.det(lat)))
        if not np.isfinite(vol) or vol <= MIN_VOLUME_A3:
            issues.append(NON_POSITIVE_VOLUME)
    if z.size == 0 or not np.all(np.isfinite(z.astype(np.float64))) or np.any(z < 1) or np.any(z > MAX_VALID_Z):
        issues.append(INVALID_ATOMIC_NUMBERS)
    return (len(issues) == 0), issues
