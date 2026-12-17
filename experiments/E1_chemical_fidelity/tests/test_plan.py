import json
from pathlib import Path

import numpy as np

from e1lib.chem import SYSTEMS
from e1lib.plan import (
    atom_count_distribution, batch_seed, batches_of, build_system_plan, draw_num_atoms, load_atom_count_inputs, load_config,
    sample_id, sample_seed,
)

E1 = Path(__file__).resolve().parents[1]
CFG = load_config(E1 / "configs" / "e1_config.yaml")
STATS, GLOB = load_atom_count_inputs(CFG, E1)


def plan_for(sid, cfg=CFG, n=500, bs=125):
    d = atom_count_distribution(STATS, sid, cfg, GLOB)
    return d, build_system_plan(cfg, sid, d, n, bs)


def test_ids_and_seeds_are_reproducible_and_unique():
    _, a = plan_for("M1")
    _, b = plan_for("M1")
    assert a == b
    assert len({sample_id("E1", "C1_mattergen", "M1", r["index"]) for r in a}) == 500
    assert len({r["seed"] for r in a}) == 500
    assert sample_seed(1, "M1", 3) == sample_seed(1, "M1", 3) != sample_seed(2, "M1", 3)
    assert batch_seed(1, "M1", 0, 125) != batch_seed(1, "M2", 0, 125)


def test_matched_design_across_campaigns_and_models():
    # plan rows (atom counts, seeds) do not depend on the campaign; only the sample id prefix does
    assert sample_id("E1", "C1_mattergen", "M4", 7) == "E1-C1-M4-00007"
    assert sample_id("E1", "C2_chemforcegen", "M4", 7) == "E1-C2-M4-00007"
    assert sample_id("E1", "C1b_mattergen_nomask", "M4", 7) == "E1-C1b-M4-00007"


def test_atom_counts_respect_support_and_number_of_elements():
    for sid, spec in SYSTEMS.items():
        d, rows = plan_for(sid)
        n_el = len(spec["elements"])
        nums = np.array([r["num_atoms"] for r in rows])
        assert nums.min() >= n_el and nums.max() <= 20
        assert d["support"] == [n_el, 20]
        assert abs(sum(d["probabilities"].values()) - 1) < 1e-9


def test_system_absent_from_omat24_falls_back_to_global_distribution():
    d, _ = plan_for("M3")
    assert d["source"] == "global_omat24"


def test_batches_partition_the_plan():
    _, rows = plan_for("M2", bs=125)
    b = batches_of(rows)
    assert sorted(b) == [0, 1, 2, 3] and all(len(v) == 125 for v in b.values())
    assert [r["index"] for v in b.values() for r in v] == list(range(500))
    assert len({r["batch_seed"] for r in b[0]}) == 1


def test_stratified_draw_follows_target_distribution():
    d, _ = plan_for("M4")
    nums = draw_num_atoms(d, 500, CFG["base_seed"], "M4")
    for k, p in d["probabilities"].items():
        assert abs((nums == int(k)).mean() - p) <= 1.0 / 500 + 1e-9
