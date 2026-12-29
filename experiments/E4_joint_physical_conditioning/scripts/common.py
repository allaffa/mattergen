#!/usr/bin/env python
"""Shared E4/E5 manifest, geometry and statistical helpers."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import json
from scipy.stats import spearmanr, wasserstein_distance

REPO = Path(__file__).resolve().parents[3]
E1 = REPO / "experiments" / "E1_chemical_fidelity"
E3 = REPO / "experiments" / "E3_force_validation"
SYSTEM_IDS = ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8")

ABSOLUTE_TOLERANCES = np.array([0.01, 0.025, 0.05, 0.10, 0.20, 0.50])
RELATIVE_TOLERANCES = np.array([0.10, 0.20, 0.30, 0.50, 1.00])
TARGETS = np.array([0.01, 0.1, 0.5, 1.0, 2.0])


def wilson(ok: np.ndarray, confidence: float = 0.95) -> tuple[float, float]:
    from scipy.stats import norm

    n = len(ok)
    if n == 0:
        return np.nan, np.nan
    p = float(np.mean(ok))
    z = norm.ppf(0.5 + confidence / 2)
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def independent_rate_difference(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    observed = float(a.mean() - b.mean())
    boot = np.array([
        rng.choice(a, len(a), replace=True).mean() - rng.choice(b, len(b), replace=True).mean()
        for _ in range(n_boot)
    ])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"difference": observed, "ci_lo": float(lo), "ci_hi": float(hi)}


def paired_rate_difference(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    if len(a) != len(b):
        raise ValueError("paired samples must have equal length")
    rng = np.random.default_rng(seed)
    d = a.astype(float) - b.astype(float)
    boot = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"difference": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi)}


def force_errors(measured: np.ndarray, target: float) -> dict:
    measured = np.asarray(measured, dtype=float)
    valid = np.isfinite(measured)
    absolute = np.abs(measured - target)
    relative = absolute / target
    log = np.abs(np.log10(np.clip(measured, 1e-12, None) / target))
    rng = np.random.default_rng(20261227)
    finite = measured[valid]
    if len(finite):
        boot_median = np.median(
            finite[rng.integers(0, len(finite), size=(500, len(finite)))], axis=1
        )
        median_lo, median_hi = np.percentile(boot_median, [2.5, 97.5])
        boot_mae = np.mean(
            absolute[valid][rng.integers(0, int(valid.sum()), size=(500, int(valid.sum())))],
            axis=1,
        )
        mae_lo, mae_hi = np.percentile(boot_mae, [2.5, 97.5])
    else:
        median_lo = median_hi = mae_lo = mae_hi = np.nan
    return {
        "n": int(len(measured)),
        "n_evaluated": int(valid.sum()),
        "mean_force": float(np.mean(measured[valid])) if valid.any() else np.nan,
        "median_force": float(np.median(measured[valid])) if valid.any() else np.nan,
        "median_force_ci_lo": float(median_lo),
        "median_force_ci_hi": float(median_hi),
        "q25_force": float(np.quantile(measured[valid], 0.25)) if valid.any() else np.nan,
        "q75_force": float(np.quantile(measured[valid], 0.75)) if valid.any() else np.nan,
        "mae": float(np.mean(absolute[valid])) if valid.any() else np.nan,
        "mae_ci_lo": float(mae_lo),
        "mae_ci_hi": float(mae_hi),
        "rmse": float(np.sqrt(np.mean(absolute[valid] ** 2))) if valid.any() else np.nan,
        "median_log_error": float(np.median(log[valid])) if valid.any() else np.nan,
        "typical_fold_error": float(10 ** np.median(log[valid])) if valid.any() else np.nan,
        "relative_bias": float(np.median((measured[valid] - target) / target)) if valid.any() else np.nan,
    }


def periodic_descriptor(atoms, n_rdf_bins: int = 32, rdf_cutoff: float = 6.0) -> tuple[np.ndarray, dict]:
    from ase.neighborlist import neighbor_list
    from ase.data import covalent_radii

    z = atoms.numbers
    if len(z) == 0:
        raise ValueError("empty structure")
    i, j, d = neighbor_list("ijd", atoms, rdf_cutoff)
    graph = np.zeros(n_rdf_bins, dtype=float)
    counts = np.zeros(len(z), dtype=int)
    if len(d):
        bins = np.minimum((d / rdf_cutoff * n_rdf_bins).astype(int), n_rdf_bins - 1)
        np.add.at(graph, bins, 1)
        graph /= max(2, len(z))
        min_ratio = float(np.min(d / (covalent_radii[z[i]] + covalent_radii[z[j]])))
        dmin = float(np.min(d))
        coord_edges = d <= 1.25 * (covalent_radii[z[i]] + covalent_radii[z[j]])
        counts = np.bincount(i[coord_edges], minlength=len(z))
        coordination_mean = float(counts.mean())
        coordination_p90 = float(np.quantile(counts, 0.9))
    else:
        min_ratio, dmin, coordination_mean, coordination_p90 = np.inf, np.inf, 0.0, 0.0
    lengths = np.asarray(atoms.cell.lengths(), dtype=float)
    angles = np.asarray(atoms.cell.angles(), dtype=float)
    composition = np.zeros(100, dtype=float)
    np.add.at(composition, z[z <= 100] - 1, 1)
    composition /= len(z)
    volume_per_atom = abs(float(atoms.get_volume())) / len(z)
    descriptor = np.concatenate(
        [
            graph,
            np.log(np.clip(lengths, 1e-4, None)),
            angles / 180,
            composition,
            [np.log(max(volume_per_atom, 1e-4)), coordination_mean / max(1, len(z))],
        ]
    )
    meta = {
        "num_atoms": len(z),
        "volume_per_atom": volume_per_atom,
        "dmin": dmin,
        "dmin_over_radii": min_ratio,
        "coordination_mean": coordination_mean,
        "coordination_p90": coordination_p90,
        "element_coordination": json.dumps({
            str(int(element)): float(counts[z == element].mean())
            for element in np.unique(z)
            if (z == element).any() and len(counts[z == element])
        }, sort_keys=True),
        "min_cell_height": float(np.min(atoms.get_volume() / np.linalg.norm(np.cross(atoms.cell[[1, 2, 0]], atoms.cell[[2, 0, 1]]), axis=1))),
        "lattice_a": float(lengths[0]),
        "lattice_b": float(lengths[1]),
        "lattice_c": float(lengths[2]),
        "angle_alpha": float(angles[0]),
        "angle_beta": float(angles[1]),
        "angle_gamma": float(angles[2]),
    }
    return descriptor, meta


def pairwise_diversity(values: np.ndarray, max_pairs: int = 10_000, seed: int = 0) -> dict:
    values = np.asarray(values)
    if len(values) < 2:
        return {"n": len(values), "mean": np.nan, "median": np.nan, "q90": np.nan, "nearest_mean": np.nan}
    rng = np.random.default_rng(seed)
    n = len(values)
    n_pairs = min(max_pairs, n * (n - 1) // 2)
    a = rng.integers(0, n, 2 * n_pairs)
    b = rng.integers(0, n, 2 * n_pairs)
    mask = a != b
    a, b = a[mask][:n_pairs], b[mask][:n_pairs]
    d = np.linalg.norm(values[a] - values[b], axis=1)
    nearest = []
    for start in range(0, n, 128):
        block = values[start : start + 128]
        delta = np.linalg.norm(block[:, None] - values[None, :], axis=2)
        np.fill_diagonal(delta[:, start : start + len(block)], np.inf)
        nearest.extend(delta.min(axis=1))
    return {
        "n": n,
        "n_pairs": len(d),
        "mean": float(np.mean(d)),
        "median": float(np.median(d)),
        "q90": float(np.quantile(d, 0.9)),
        "nearest_mean": float(np.mean(nearest)),
    }


def distribution_distance(a: np.ndarray, b: np.ndarray, n: int = 512, seed: int = 0) -> float:
    """Energy distance in standardized descriptor space for two finite samples."""
    rng = np.random.default_rng(seed)
    a = np.asarray(a)
    b = np.asarray(b)
    ia = rng.choice(len(a), min(n, len(a)), replace=False)
    ib = rng.choice(len(b), min(n, len(b)), replace=False)
    cross = np.linalg.norm(a[ia, None] - b[None, ib], axis=2)
    aa = np.linalg.norm(a[ia, None] - a[None, ia], axis=2)
    bb = np.linalg.norm(b[ib, None] - b[None, ib], axis=2)
    return float(np.sqrt(max(0.0, 2 * cross.mean() - aa.mean() - bb.mean())))


def force_target_correlation(df: pd.DataFrame) -> dict:
    grouped = df.groupby("target_force_rms").force_rms.median().sort_index()
    rho = spearmanr(grouped.index, grouped.values).statistic
    return {"spearman": float(rho), "n_targets": len(grouped)}
