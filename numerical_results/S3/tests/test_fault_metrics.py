import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "numerical_results/S3/scripts"))
from analyze_faults import analyze_trial  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_adios_recovery_metrics(tmp_path):
    (tmp_path / "telemetry").mkdir()
    manifest = {
        "platform": "aurora", "fault_scenario": "adios_read", "fault_failures": "2",
        "fault_rank": "1", "nodes": 1, "trial": 1, "ranks": 2,
    }
    (tmp_path / "job_manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "scheduler_result.json").write_text(json.dumps({"job_state": "F", "Exit_status": "0"}))
    for rank in (0, 1):
        _write_jsonl(tmp_path / "telemetry" / f"rank-{rank:06d}.jsonl", [
            {"event": "rank_initialized", "rank": rank, "world_size": 2},
            {"event": "optimizer_step", "global_step": 5, "elapsed_seconds": 1.0,
             "data_seconds": 0.01, "parameter_checksum": 1.0},
            {"event": "rank_finished"},
        ])
    _write_jsonl(tmp_path / "telemetry/fault-rank-000001.jsonl", [
        {"action": "adios_read_injected", "rank": 1, "time_ns": 1},
        {"action": "adios_read_injected", "rank": 1, "time_ns": 2},
        {"action": "adios_read_recovered", "rank": 1, "time_ns": 1_000_000_003},
    ])
    row = analyze_trial(tmp_path)
    assert row["scenario"] == "adios_read_2_failures"
    assert row["detected"] == row["localized"] == row["automatic_recovery"] == 1
    assert np.isclose(row["recovery_latency_seconds"], 1.0, atol=3e-9)


def test_straggler_uses_injected_data_stage(tmp_path):
    (tmp_path / "telemetry").mkdir()
    manifest = {
        "platform": "aurora", "fault_scenario": "straggler", "fault_delay_seconds": "0.10",
        "fault_rank": "1", "fault_step": "4", "nodes": 1, "trial": 1, "ranks": 2,
    }
    (tmp_path / "job_manifest.json").write_text(json.dumps(manifest))
    for rank, data in ((0, 0.01), (1, 0.12)):
        _write_jsonl(tmp_path / "telemetry" / f"rank-{rank:06d}.jsonl", [
            {"event": "rank_initialized", "rank": rank, "world_size": 2},
            {"event": "optimizer_step", "global_step": 5, "elapsed_seconds": 1.0,
             "data_seconds": data, "parameter_checksum": 1.0},
            {"event": "rank_finished"},
        ])
    _write_jsonl(tmp_path / "telemetry/fault-rank-000001.jsonl", [
        {"action": "delay_injected", "rank": 1, "time_ns": 1},
    ])
    row = analyze_trial(tmp_path)
    assert row["detected"] == row["localized"] == 1
    assert np.isclose(row["additional_runtime"], 0.11)
