import math

import pytest

from e1lib.chem import (
    EXACT, MISSING_AND_UNWANTED, MISSING_ONLY, UNEVALUABLE, UNWANTED_ONLY, classify, generated_elements,
    parse_elements, system_string, wilson_interval,
)
from e1lib.metrics import newcombe_difference


def test_canonicalization_of_element_sets():
    ref = frozenset({"Li", "Ti", "O"})
    for spec in ["Li-Ti-O", "O-Ti-Li", "Li Ti O", "Li,Ti,O", "LiTiO", ["Ti", "O", "Li", "Li"], [3, 22, 8], ("O", "Ti", "Li")]:
        assert parse_elements(spec) == ref
    assert system_string(["Ti", "O", "Li"]) == "Li-O-Ti"
    with pytest.raises(ValueError):
        parse_elements("Li-Xx-O")
    with pytest.raises(ValueError):
        parse_elements([])
    with pytest.raises(ValueError):
        parse_elements([0])


def test_exact_chemical_system_matching():
    assert classify("Li-Ti-O", {"Li", "Ti", "O"}) == EXACT
    assert classify("Li-Ti-O", generated_elements([3, 3, 22, 8, 8, 8])) == EXACT  # stoichiometry is irrelevant


def test_missing_elements_only():
    assert classify("Li-Ti-O", {"Li", "O"}) == MISSING_ONLY
    assert classify("Nb-Ta-V-Hf-Zr-Ti", {"Nb", "Ta"}) == MISSING_ONLY


def test_unwanted_elements_only():
    assert classify("Li-Ti-O", {"Li", "Ti", "O", "Fe"}) == UNWANTED_ONLY


def test_missing_and_unwanted_simultaneously():
    assert classify("Li-Ti-O", {"Li", "O", "Fe"}) == MISSING_AND_UNWANTED
    assert classify("Si-C", {"Ge"}) == MISSING_AND_UNWANTED


def test_unreadable_atomic_identities_are_unevaluable():
    assert generated_elements([3, 0, 8]) is None
    assert generated_elements([3, 101]) is None  # mask token
    assert classify("Li-O", generated_elements([3, 101])) == UNEVALUABLE


def test_wilson_interval_reference_values():
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=1e-3)
    lo, hi = wilson_interval(5, 10)
    assert (lo, hi) == (pytest.approx(0.2366, abs=1e-3), pytest.approx(0.7634, abs=1e-3))
    lo, hi = wilson_interval(500, 500)
    assert hi == 1.0 and lo == pytest.approx(0.99236, abs=1e-4)
    assert all(math.isnan(v) for v in wilson_interval(0, 0))
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_newcombe_difference_is_zero_for_equal_rates_and_brackets_difference():
    d, lo, hi = newcombe_difference(50, 100, 50, 100)
    assert d == 0 and lo < 0 < hi and lo == pytest.approx(-hi)
    d, lo, hi = newcombe_difference(20, 100, 60, 100)
    assert d == pytest.approx(0.4) and lo < d < hi and lo > 0
