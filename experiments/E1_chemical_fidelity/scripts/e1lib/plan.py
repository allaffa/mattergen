"""Deterministic sample plan: atom-count distributions, sample identifiers, seeds, batches."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from .chem import SYSTEMS, parse_elements, system_string


def load_config(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def system_dirname(sid: str) -> str:
    return f"{sid}_{SYSTEMS[sid]['label']}"


def campaign_code(campaign: str) -> str:
    return campaign.split("_")[0]


def sample_id(plan_id: str, campaign: str, sid: str, index: int) -> str:
    return f"{plan_id}-{campaign_code(campaign)}-{sid}-{index:05d}"


def _u32(*parts) -> int:
    ss = np.random.SeedSequence([int(p) if isinstance(p, (int, np.integer)) else int.from_bytes(hashlib.sha256(str(p).encode()).digest()[:4], "little") for p in parts])
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def sample_seed(base_seed: int, sid: str, index: int) -> int:
    """Per-sample seed (identical for every campaign: matched design)."""
    return _u32(base_seed, "sample", sid, index)


def batch_seed(base_seed: int, sid: str, batch_index: int, batch_size: int) -> int:
    """Seed used to initialise the torch RNG immediately before sampling a batch (identical for every campaign)."""
    return _u32(base_seed, "batch", sid, batch_index, batch_size)


# ----------------------------------------------------------------------------- atom-count distributions
def _restrict(hist: dict[int, int], lo: int, hi: int) -> dict[int, int]:
    return {int(k): int(v) for k, v in hist.items() if lo <= int(k) <= hi and v > 0}


def _merge(*hists: dict) -> dict[int, int]:
    out: dict[int, int] = {}
    for h in hists:
        for k, v in h.items():
            out[int(k)] = out.get(int(k), 0) + int(v)
    return out


def atom_count_distribution(stats: dict, sid: str, cfg: dict, global_hist: dict) -> dict:
    """Common feasible atom-count distribution of one chemical system.

    Support = [n_elements, max_atoms]. Source order: exact OMat24 system (train+val), OMat24
    configurations containing all requested elements, global OMat24 histogram.
    """
    ac = cfg["atom_counts"]
    n_el = len(parse_elements(SYSTEMS[sid]["elements"]))
    lo, hi = n_el, int(ac["max_atoms"])
    candidates = []
    for source, key in (("exact_system", "natoms_exact_hist"), ("superset_systems", "natoms_superset_hist")):
        h = _merge(*[stats["splits"][s]["systems"].get(sid, {}).get(key, {}) for s in stats["splits"]])
        candidates.append((source, h))
    candidates.append(("global_omat24", _merge(*global_hist.values())))
    order = {name: h for name, h in candidates}
    for name in ac["fallback_order"]:
        h = order[name]
        restricted = _restrict(h, lo, hi)
        n_total = sum(h.values())
        n_in = sum(restricted.values())
        if n_in >= int(ac["min_support_count"]):
            tot = float(n_in)
            probs = {k: v / tot for k, v in sorted(restricted.items())}
            return {
                "system_id": sid,
                "system": system_string(SYSTEMS[sid]["elements"]),
                "source": name,
                "support": [lo, hi],
                "n_omat24_configs_in_source": int(n_total),
                "n_omat24_configs_in_support": int(n_in),
                "probabilities": {str(k): p for k, p in probs.items()},
            }
    raise RuntimeError(f"No atom-count source with >= {ac['min_support_count']} configurations for {sid}")


def draw_num_atoms(dist: dict, n: int, base_seed: int, sid: str) -> np.ndarray:
    """Stratified inverse-CDF draw (low variance), then a seeded permutation."""
    ks = np.array(sorted(int(k) for k in dist["probabilities"]))
    ps = np.array([dist["probabilities"][str(k)] for k in ks])
    cdf = np.cumsum(ps)
    cdf[-1] = 1.0
    rng = np.random.default_rng(np.random.SeedSequence([base_seed, _u32("natoms", sid)]))
    u = (np.arange(n) + rng.random(n)) / n
    nums = ks[np.searchsorted(cdf, u, side="right").clip(max=len(ks) - 1)]
    return rng.permutation(nums)


def build_system_plan(cfg: dict, sid: str, dist: dict, n_samples: int | None = None, batch_size: int | None = None) -> list[dict]:
    n = int(n_samples if n_samples is not None else cfg["n_samples_per_system"])
    bs = int(batch_size if batch_size is not None else cfg["batch_size"])
    base = int(cfg["base_seed"])
    nums = draw_num_atoms(dist, n, base, sid)
    rows = []
    for i in range(n):
        b = i // bs
        rows.append(
            {
                "system_id": sid,
                "index": i,
                "num_atoms": int(nums[i]),
                "seed": sample_seed(base, sid, i),
                "batch_index": b,
                "index_in_batch": i - b * bs,
                "batch_seed": batch_seed(base, sid, b, bs),
            }
        )
    return rows


def batches_of(plan_rows: list[dict]) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for r in plan_rows:
        out.setdefault(r["batch_index"], []).append(r)
    return out


def load_atom_count_inputs(cfg: dict, e1_root: Path):
    stats = json.load(open(e1_root / cfg["atom_counts"]["stats_file"]))
    glob = json.load(open(e1_root / "dataset_statistics" / "omat24_global_natoms_hist.json"))
    return stats, glob
