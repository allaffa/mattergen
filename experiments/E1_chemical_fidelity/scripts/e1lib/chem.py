"""Chemical-system definitions, element-set canonicalization, fidelity outcomes, Wilson CIs."""
from __future__ import annotations

import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

from ase.data import atomic_numbers as _SYM2Z
from ase.data import chemical_symbols as _Z2SYM

# Mutually exclusive outcomes (spec section 9)
EXACT = "exact"
MISSING_ONLY = "missing_only"
UNWANTED_ONLY = "unwanted_only"
MISSING_AND_UNWANTED = "missing_and_unwanted"
UNEVALUABLE = "unevaluable"  # atomic identities not readable (invalid Z) or generation failed
OUTCOMES = (EXACT, MISSING_ONLY, UNWANTED_ONLY, MISSING_AND_UNWANTED, UNEVALUABLE)

# Highest atomic number the models can emit as an element (D3PM dim=101 -> Z=1..100; Z=101 is the mask token)
MAX_VALID_Z = 100

SYSTEM_SETS = {
    "E1": {
        "M1": {"label": "Li-Ti-O", "elements": ["Li", "Ti", "O"], "class": "Battery electrode materials"},
        "M2": {"label": "Cd-Zn-Te", "elements": ["Cd", "Zn", "Te"], "class": "Radiation-detection semiconductors"},
        "M3": {"label": "Nb-Ta-V-Hf-Zr-Ti", "elements": ["Nb", "Ta", "V", "Hf", "Zr", "Ti"], "class": "Refractory high-entropy alloys"},
        "M4": {"label": "Si-C", "elements": ["Si", "C"], "class": "Nuclear structural ceramics"},
        "M5": {"label": "Cs-Pb-I", "elements": ["Cs", "Pb", "I"], "class": "Inorganic halide perovskites"},
        "M6": {"label": "Mg-H", "elements": ["Mg", "H"], "class": "Metal hydrides"},
        "M7": {"label": "Ba-Ti-O", "elements": ["Ba", "Ti", "O"], "class": "Ferroelectric and dielectric ceramics"},
        "M8": {"label": "Bi-Te", "elements": ["Bi", "Te"], "class": "Thermoelectric materials"},
    },
    # Follow-up: O* have zero exact-system configurations in OMat24 train+val; I* are present controls.
    "E1OOD": {
        "O1": {"label": "Nb-Ta-Ti-Zr", "elements": ["Nb", "Ta", "Ti", "Zr"], "class": "absent: refractory alloy"},
        "O2": {"label": "Co-Fe-Mn-Ni", "elements": ["Co", "Fe", "Mn", "Ni"], "class": "absent: 3d transition-metal alloy"},
        "O3": {"label": "Mo-Nb-Ta-V-W", "elements": ["Mo", "Nb", "Ta", "V", "W"], "class": "absent: refractory alloy"},
        "O4": {"label": "Co-Cr-Fe-Mn-Ni", "elements": ["Co", "Cr", "Fe", "Mn", "Ni"], "class": "absent: 3d transition-metal alloy"},
        "O5": {"label": "Al-Co-Cr-Fe-Ni", "elements": ["Al", "Co", "Cr", "Fe", "Ni"], "class": "absent: 3d transition-metal alloy"},
        "O6": {"label": "Li-La-Zr-Ta-O", "elements": ["Li", "La", "Zr", "Ta", "O"], "class": "absent: oxide"},
        "O7": {"label": "Co-Cu-Mg-Ni-Zn-O", "elements": ["Co", "Cu", "Mg", "Ni", "Zn", "O"], "class": "absent: oxide"},
        "O8": {"label": "Ba-Ca-Sr-Ti-Zr-O", "elements": ["Ba", "Ca", "Sr", "Ti", "Zr", "O"], "class": "absent: oxide"},
        "I1": {"label": "Mo-Nb-Ta-W", "elements": ["Mo", "Nb", "Ta", "W"], "class": "present: refractory alloy"},
        "I2": {"label": "Hf-Nb-Ti-Zr", "elements": ["Hf", "Nb", "Ti", "Zr"], "class": "present: refractory alloy"},
        "I3": {"label": "Co-Mg-Ni-O", "elements": ["Co", "Mg", "Ni", "O"], "class": "present: oxide"},
        "I4": {"label": "Li-Co-Mn-Ni-O", "elements": ["Li", "Co", "Mn", "Ni", "O"], "class": "present: oxide"},
    },
}
SYSTEM_SET = os.environ.get("E1_SYSTEM_SET", "E1")
SYSTEMS = SYSTEM_SETS[SYSTEM_SET]
PLAN_ID = SYSTEM_SET
_E1_DIR = Path(__file__).resolve().parents[2]
WORK_ROOT = _E1_DIR if SYSTEM_SET == "E1" else _E1_DIR / "ood"  # configs/, results/, analysis/, ... of the active set


def parse_elements(spec) -> frozenset[str]:
    """Canonicalize a chemical-system specification into a frozenset of element symbols.

    Accepts 'Li-Ti-O', 'Li Ti O', 'LiTiO', 'Li,Ti,O', an iterable of symbols, or an iterable of
    atomic numbers. Order and duplicates are irrelevant. Raises ValueError for unknown symbols.
    """
    if isinstance(spec, str):
        tokens = [t for t in re.split(r"[\s,;\-_/]+", spec.strip()) if t]
        if len(tokens) == 1:  # run-together symbols such as 'LiTiO'
            tokens = re.findall(r"[A-Z][a-z]?", tokens[0])
            if "".join(tokens) != spec.strip():
                raise ValueError(f"Cannot parse chemical system {spec!r}")
    else:
        tokens = list(spec)
    out = set()
    for t in tokens:
        if isinstance(t, (int,)) or (hasattr(t, "__index__") and not isinstance(t, str)):
            z = int(t)
            if not (1 <= z < len(_Z2SYM)):
                raise ValueError(f"Invalid atomic number {z}")
            out.add(_Z2SYM[z])
        else:
            t = str(t).strip()
            if t not in _SYM2Z or t == "X":
                raise ValueError(f"Unknown element symbol {t!r}")
            out.add(t)
    if not out:
        raise ValueError("Empty chemical system")
    return frozenset(out)


def system_string(elements: Iterable[str]) -> str:
    """Canonical hyphenated string, alphabetical, e.g. frozenset({'O','Ti','Li'}) -> 'Li-O-Ti'."""
    return "-".join(sorted(parse_elements(elements)))


def symbols_to_z(symbols: Iterable[str]) -> list[int]:
    return sorted(_SYM2Z[s] for s in parse_elements(symbols))


def element_mask(symbols: Iterable[str]) -> tuple[int, int]:
    """128-bit element-set mask as (lo, hi) uint64 words; bit z of lo for z<64, bit z-64 of hi otherwise."""
    lo = hi = 0
    for z in symbols_to_z(symbols):
        if z < 64:
            lo |= 1 << z
        else:
            hi |= 1 << (z - 64)
    return lo, hi


def valid_atomic_numbers(z: Sequence[int]) -> bool:
    return len(z) > 0 and all(1 <= int(v) <= MAX_VALID_Z for v in z)


def generated_elements(z: Sequence[int]) -> frozenset[str] | None:
    """Element set of a configuration; None when any atomic identity is unreadable."""
    if not valid_atomic_numbers(z):
        return None
    return frozenset(_Z2SYM[int(v)] for v in z)


def classify(requested: Iterable[str], generated: Iterable[str] | None) -> str:
    """Classify the chemical outcome of one configuration against the requested element set."""
    req = parse_elements(requested)
    if generated is None:
        return UNEVALUABLE
    gen = frozenset(generated)
    missing = req - gen
    unwanted = gen - req
    if not missing and not unwanted:
        return EXACT
    if missing and not unwanted:
        return MISSING_ONLY
    if not missing and unwanted:
        return UNWANTED_ONLY
    return MISSING_AND_UNWANTED


def composition_counts(z: Sequence[int]) -> dict[str, int]:
    c = Counter(_Z2SYM[int(v)] for v in z)
    return {k: c[k] for k in sorted(c)}


def reduced_formula(counts: dict[str, int]) -> str:
    """Reduced (gcd-normalised) formula with alphabetically sorted elements, e.g. 'Li4Ti5O12' -> 'Li4O12Ti5'."""
    g = 0
    for v in counts.values():
        g = math.gcd(g, v)
    g = g or 1
    return "".join(f"{k}{v // g if v // g != 1 else ''}" for k, v in sorted(counts.items()))


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion. Returns (nan, nan) when n == 0."""
    if n <= 0:
        return (float("nan"), float("nan"))
    if not (0 <= k <= n):
        raise ValueError("k must satisfy 0 <= k <= n")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # the interval always contains the point estimate (guards against floating-point round-off at k=0 and k=n)
    return (min(p, max(0.0, centre - half)), max(p, min(1.0, centre + half)))
