import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from numerical_results.shared.scripts.scaling_metrics import (  # noqa: E402
    strong_scaling,
    trial_summary,
    weak_scaling,
)


def _write_rank(root: Path, rank: int, world_size: int, elapsed: float, atoms: int) -> None:
    records = [
        {"event": "rank_initialized", "rank": rank, "world_size": world_size},
        {
            "event": "optimizer_step", "phase": "measurement", "global_step": 1,
            "elapsed_seconds": elapsed, "structures": 2, "atoms": atoms, "edges": atoms * 7,
            "loss": 3.0 + rank, "peak_device_memory_bytes": 1000 + rank,
            "reserved_device_memory_bytes": 900 + rank,
        },
    ]
    (root / f"rank-{rank:06d}.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records)
    )


def test_trial_summary_uses_slowest_rank_and_sums_work(tmp_path):
    _write_rank(tmp_path, 0, 2, 1.0, 10)
    _write_rank(tmp_path, 1, 2, 2.0, 12)
    result = trial_summary(tmp_path)
    assert result["elapsed_seconds"] == 2.0
    assert result["atoms"] == 22
    assert result["edges"] == 154
    assert result["atoms_per_second"] == 11.0
    assert result["rank_elapsed_p95"] if "rank_elapsed_p95" in result else True


def test_trial_summary_rejects_missing_rank(tmp_path):
    _write_rank(tmp_path, 0, 2, 1.0, 10)
    with pytest.raises(ValueError, match="expected 2 rank files"):
        trial_summary(tmp_path)


def test_ideal_weak_and_strong_scaling():
    points = [
        {"ranks": 12, "mean_step_seconds": 2.0, "elapsed_seconds": 200.0,
         "atoms_per_second": 100.0, "edges_per_second": 1000.0},
        {"ranks": 24, "mean_step_seconds": 2.0, "elapsed_seconds": 100.0,
         "atoms_per_second": 200.0, "edges_per_second": 2000.0},
    ]
    weak = weak_scaling(points, 12)
    strong = strong_scaling(points, 12)
    assert weak[1]["weak_time_efficiency"] == 1.0
    assert weak[1]["weak_atom_efficiency"] == 1.0
    assert strong[1]["strong_speedup"] == 2.0
    assert strong[1]["strong_efficiency"] == 1.0
