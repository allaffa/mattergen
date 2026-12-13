import json
from pathlib import Path

from e1lib.chem import SYSTEM_SETS, parse_elements

OOD = SYSTEM_SETS["E1OOD"]
STATS = Path(__file__).resolve().parents[1] / "ood" / "dataset_statistics" / "omat24_chemsys_stats.json"


def test_ood_absent_systems_have_no_exact_or_superset_omat24_configurations():
    s = json.load(open(STATS))["splits"]
    for sid, spec in OOD.items():
        n = sum(s[sp]["systems"][sid]["n_exact"] for sp in ("train", "val"))
        if sid.startswith("O"):
            assert n == 0 and all(s[sp]["systems"][sid]["n_superset"] == 0 for sp in ("train", "val")), sid
        else:
            assert n > 0, sid


def test_ood_set_has_no_duplicate_systems_and_no_overlap_with_e1():
    sets = [parse_elements(v["elements"]) for v in OOD.values()]
    assert len(set(sets)) == len(sets)
    assert not set(sets) & {parse_elements(v["elements"]) for v in SYSTEM_SETS["E1"].values()}
