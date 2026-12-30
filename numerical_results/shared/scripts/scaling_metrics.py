from __future__ import annotations

import json
from pathlib import Path
from statistics import median
from typing import Iterable

import numpy as np


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def trial_summary(trial_dir: Path) -> dict:
    ranks = {}
    metadata = []
    for path in sorted(Path(trial_dir).glob("rank-*.jsonl")):
        records = read_jsonl(path)
        init = next(record for record in records if record["event"] == "rank_initialized")
        steps = [record for record in records if record["event"] == "optimizer_step"]
        measured = [record for record in steps if record["phase"] == "measurement"]
        ranks[int(init["rank"])] = measured
        metadata.append(init)
    if not ranks:
        raise ValueError(f"no rank telemetry in {trial_dir}")
    expected_ranks = int(metadata[0]["world_size"])
    if len(ranks) != expected_ranks or sorted(ranks) != list(range(expected_ranks)):
        raise ValueError(f"expected {expected_ranks} rank files, found {sorted(ranks)}")

    common_steps = set.intersection(*(set(row["global_step"] for row in rows) for rows in ranks.values()))
    if not common_steps:
        raise ValueError(f"no common measurement steps in {trial_dir}")
    per_step = []
    for step in sorted(common_steps):
        rows = [next(row for row in ranks[rank] if row["global_step"] == step) for rank in sorted(ranks)]
        per_step.append(
            {
                "global_step": step,
                "global_elapsed_seconds": max(row["elapsed_seconds"] for row in rows),
                "structures": sum(int(row["structures"]) for row in rows),
                "atoms": sum(int(row["atoms"]) for row in rows),
                "edges": sum(int(row["edges"]) for row in rows),
                "loss": float(np.mean([row["loss"] for row in rows])),
                "rank_elapsed_min": min(row["elapsed_seconds"] for row in rows),
                "rank_elapsed_median": float(np.median([row["elapsed_seconds"] for row in rows])),
                "rank_elapsed_max": max(row["elapsed_seconds"] for row in rows),
                "rank_elapsed_p95": float(np.percentile([row["elapsed_seconds"] for row in rows], 95)),
                "rank_atoms_min": min(int(row["atoms"]) for row in rows),
                "rank_atoms_median": float(np.median([int(row["atoms"]) for row in rows])),
                "rank_atoms_max": max(int(row["atoms"]) for row in rows),
                "rank_edges_min": min(int(row["edges"]) for row in rows),
                "rank_edges_median": float(np.median([int(row["edges"]) for row in rows])),
                "rank_edges_max": max(int(row["edges"]) for row in rows),
            }
        )
    elapsed = sum(row["global_elapsed_seconds"] for row in per_step)
    atoms = sum(row["atoms"] for row in per_step)
    structures = sum(row["structures"] for row in per_step)
    edges = sum(row["edges"] for row in per_step)
    return {
        "ranks": expected_ranks,
        "measured_steps": len(per_step),
        "elapsed_seconds": elapsed,
        "mean_step_seconds": elapsed / len(per_step),
        "median_step_seconds": median(row["global_elapsed_seconds"] for row in per_step),
        "structures": structures,
        "atoms": atoms,
        "edges": edges,
        "atoms_per_optimizer_step": atoms / len(per_step),
        "edges_per_optimizer_step": edges / len(per_step),
        "structures_per_optimizer_step": structures / len(per_step),
        "structures_per_second": structures / elapsed,
        "atoms_per_second": atoms / elapsed,
        "edges_per_second": edges / elapsed,
        "mean_loss": float(np.mean([row["loss"] for row in per_step])),
        "peak_device_memory_bytes": max(
            row["peak_device_memory_bytes"] for rows in ranks.values() for row in rows
        ),
        "peak_reserved_device_memory_bytes": max(
            row["reserved_device_memory_bytes"] for rows in ranks.values() for row in rows
        ),
        "peak_host_memory_bytes": max(
            row.get("peak_host_memory_bytes", 0) for rows in ranks.values() for row in rows
        ),
        "steps": per_step,
    }


def weak_scaling(points: Iterable[dict], baseline_ranks: int) -> list[dict]:
    rows = list(points)
    baseline = next(row for row in rows if int(row["ranks"]) == baseline_ranks)
    result = []
    for row in rows:
        scale = int(row["ranks"]) / baseline_ranks
        result.append(
            {
                **row,
                "weak_time_efficiency": float(baseline["mean_step_seconds"] / row["mean_step_seconds"]),
                "weak_atom_efficiency": float(row["atoms_per_second"] / (scale * baseline["atoms_per_second"])),
                "weak_edge_efficiency": float(row["edges_per_second"] / (scale * baseline["edges_per_second"])),
            }
        )
    return result


def strong_scaling(points: Iterable[dict], baseline_ranks: int) -> list[dict]:
    rows = list(points)
    baseline = next(row for row in rows if int(row["ranks"]) == baseline_ranks)
    result = []
    for row in rows:
        scale = int(row["ranks"]) / baseline_ranks
        speedup = float(baseline["elapsed_seconds"] / row["elapsed_seconds"])
        result.append(
            {
                **row,
                "strong_speedup": speedup,
                "strong_efficiency": speedup / scale,
            }
        )
    return result


def aggregate_trials(trials: Iterable[dict]) -> dict:
    rows = list(trials)
    if not rows:
        raise ValueError("cannot aggregate empty trials")
    keys = (
        "elapsed_seconds", "mean_step_seconds", "structures_per_second",
        "atoms_per_second", "edges_per_second", "allocated_wall_seconds",
        "allocated_node_hours", "allocated_device_hours",
    )
    result = dict(rows[0])
    result["trials"] = len(rows)
    for key in keys:
        values = [float(row[key]) for row in rows]
        result[key] = float(np.median(values))
        result[f"{key}_median"] = result[key]
        result[f"{key}_min"] = min(values)
        result[f"{key}_max"] = max(values)
    return result
