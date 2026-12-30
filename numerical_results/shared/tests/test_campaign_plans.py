import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from numerical_results.shared.scripts.submit_aurora_scaling import plan  # noqa: E402
from numerical_results.shared.scripts.submit_aurora_faults import plan as fault_plan  # noqa: E402


def test_s1_keeps_constant_local_workload_through_1024_nodes():
    rows = plan("S1", 1024, 3, smoke=False)
    assert {row["local_batch"] for row in rows} == {32}
    assert max(row["nodes"] for row in rows) == 1024
    assert sum(row["nodes"] == 1024 for row in rows) == 1
    assert all(row["warmup_steps"] == 20 and row["measured_steps"] == 100 for row in rows)


def test_s2_keeps_fixed_global_workload_without_empty_ranks():
    rows = plan("S2", 32, 3, smoke=False)
    global_batches = {row["nodes"] * 12 * row["local_batch"] for row in rows}
    assert global_batches == {384}
    assert min(row["local_batch"] for row in rows) == 1
    assert {row["loss_reduce"] for row in rows} == {"per_atom_mean"}


def test_aurora_queues_follow_scheduler_limits():
    rows = plan("S1", 1024, 1, smoke=False)
    assert next(row for row in rows if row["nodes"] == 16)["queue"] == "capacity"
    assert next(row for row in rows if row["nodes"] == 256)["queue"] == "debug-scaling"
    assert next(row for row in rows if row["nodes"] == 512)["queue"] == "prod"


def test_fault_plan_has_reference_and_bounded_repetitions():
    rows = fault_plan(1, 3)
    assert len(rows) == 27
    assert sum(row["scenario"] == "reference" for row in rows) == 3
    assert len({(row["scenario"], row["trial"]) for row in rows}) == 27
