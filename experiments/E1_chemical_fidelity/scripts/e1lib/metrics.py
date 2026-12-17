"""Metrics, confidence intervals and diagnostics computed from sample manifests only."""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from .chem import EXACT, MISSING_AND_UNWANTED, MISSING_ONLY, OUTCOMES, SYSTEMS, UNEVALUABLE, UNWANTED_ONLY, wilson_interval

OUTCOME_COLS = [EXACT, MISSING_ONLY, UNWANTED_ONLY, MISSING_AND_UNWANTED]


def _bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.astype(str).str.lower().isin(["true", "1"])


def prepare_manifest(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["structural_valid"] = _bool(df["structural_valid"])
    for c in ("structural_issues", "failure_reason", "missing_elements", "unwanted_elements", "generated_elements", "composition"):
        df[c] = df[c].fillna("").astype(str)
    return df


def newcombe_difference(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float]:
    """Difference p2 - p1 with Newcombe's hybrid-score 95% interval (Wilson-based). Returns (d, lo, hi)."""
    if n1 <= 0 or n2 <= 0:
        return (float("nan"),) * 3
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson_interval(k1, n1)
    l2, u2 = wilson_interval(k2, n2)
    d = p2 - p1
    lo = d - math.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2)
    hi = d + math.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2)
    return d, lo, hi


def summarize(manifest: pd.DataFrame, requested: dict[tuple[str, str], int]) -> pd.DataFrame:
    """One row per (campaign, system). `requested` fixes the primary-metric denominator."""
    m = prepare_manifest(manifest)
    rows = []
    for (camp, sid), n_req in sorted(requested.items()):
        g = m[(m.campaign == camp) & (m.system_id == sid)]
        success = g[g.generation_status == "success"]
        evaluable = success[success.chemical_outcome != UNEVALUABLE]
        counts = {o: int((evaluable.chemical_outcome == o).sum()) for o in OUTCOME_COLS}
        n_exact = counts[EXACT]
        lo, hi = wilson_interval(n_exact, n_req)
        clo, chi = wilson_interval(n_exact, len(evaluable))
        rows.append(
            {
                "campaign": camp, "system_id": sid, "system": SYSTEMS[sid]["label"],
                "n_requested": n_req, "n_in_manifest": len(g), "n_unaccounted": n_req - len(g),
                "n_generated": len(success), "n_generation_failures": int((g.generation_status == "failed").sum()),
                "n_not_completed": int((g.generation_status == "not_completed").sum()),
                "n_structurally_valid": int(success.structural_valid.sum()),
                "n_structural_failures": int((~success.structural_valid).sum()),
                "n_chemically_evaluable": len(evaluable),
                "n_exact": n_exact, "n_missing_only": counts[MISSING_ONLY], "n_unwanted_only": counts[UNWANTED_ONLY],
                "n_missing_and_unwanted": counts[MISSING_AND_UNWANTED],
                "n_unevaluable_or_failed": n_req - len(evaluable),
                "exact_rate": n_exact / n_req if n_req else float("nan"), "exact_ci_lo": lo, "exact_ci_hi": hi,
                "exact_rate_conditional": n_exact / len(evaluable) if len(evaluable) else float("nan"),
                "exact_cond_ci_lo": clo, "exact_cond_ci_hi": chi,
            }
        )
    return pd.DataFrame(rows)


def pooled_row(s: pd.DataFrame, camp: str) -> dict:
    g = s[s.campaign == camp]
    n_req, n_ex, n_ev = int(g.n_requested.sum()), int(g.n_exact.sum()), int(g.n_chemically_evaluable.sum())
    lo, hi = wilson_interval(n_ex, n_req)
    clo, chi = wilson_interval(n_ex, n_ev)
    return {"campaign": camp, "system_id": "ALL", "system": "Overall (pooled)", "n_requested": n_req, "n_exact": n_ex, "n_chemically_evaluable": n_ev,
            "exact_rate": n_ex / n_req if n_req else float("nan"), "exact_ci_lo": lo, "exact_ci_hi": hi,
            "exact_rate_conditional": n_ex / n_ev if n_ev else float("nan"), "exact_cond_ci_lo": clo, "exact_cond_ci_hi": chi}


def macro_bootstrap(s: pd.DataFrame, manifest: pd.DataFrame, camp_a: str, camp_b: str, n_boot: int = 4000, seed: int = 0) -> dict:
    """Equally weighted mean over systems (point estimate exact) with percentile-bootstrap 95% CIs.

    Each system's requested configurations are resampled with replacement (exact = 1, everything else 0).
    """
    rng = np.random.default_rng(seed)
    out = {}
    per: dict[str, list[np.ndarray]] = {camp_a: [], camp_b: []}
    for camp in (camp_a, camp_b):
        for sid in SYSTEMS:
            r = s[(s.campaign == camp) & (s.system_id == sid)]
            if r.empty:
                continue
            n, k = int(r.n_requested.iloc[0]), int(r.n_exact.iloc[0])
            v = np.zeros(n)
            v[:k] = 1.0
            per[camp].append(v)
    if not per[camp_a] or len(per[camp_a]) != len(per[camp_b]):
        return {}
    boots = {c: np.zeros(n_boot) for c in per}
    for c, vs in per.items():
        for v in vs:
            idx = rng.integers(0, len(v), size=(n_boot, len(v)))
            boots[c] += v[idx].mean(axis=1)
        boots[c] /= len(vs)
    for c, vs in per.items():
        pt = float(np.mean([v.mean() for v in vs]))
        out[c] = {"rate": pt, "lo": float(np.percentile(boots[c], 2.5)), "hi": float(np.percentile(boots[c], 97.5))}
    d = boots[camp_b] - boots[camp_a]
    out["diff"] = {"rate": out[camp_b]["rate"] - out[camp_a]["rate"], "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}
    return out


# ----------------------------------------------------------------------------- diagnostics (section 10)
def element_presence(manifest: pd.DataFrame) -> pd.DataFrame:
    """Presence frequency of each requested element and each unwanted element, per (campaign, system)."""
    m = prepare_manifest(manifest)
    m = m[(m.generation_status == "success") & (m.chemical_outcome != UNEVALUABLE)]
    rows = []
    for (camp, sid), g in m.groupby(["campaign", "system_id"]):
        n = len(g)
        gen = g.generated_elements.str.split(";")
        for el in SYSTEMS[sid]["elements"]:
            c = int(gen.apply(lambda x: el in x).sum())
            rows.append({"campaign": camp, "system_id": sid, "element": el, "role": "requested", "n_evaluable": n, "n_present": c, "frequency": c / n if n else float("nan")})
        unwanted: dict[str, int] = {}
        for u in g.unwanted_elements:
            for el in [x for x in u.split(";") if x]:
                unwanted[el] = unwanted.get(el, 0) + 1
        for el, c in sorted(unwanted.items(), key=lambda kv: -kv[1]):
            rows.append({"campaign": camp, "system_id": sid, "element": el, "role": "unwanted", "n_evaluable": n, "n_present": c, "frequency": c / n if n else float("nan")})
    return pd.DataFrame(rows, columns=["campaign", "system_id", "element", "role", "n_evaluable", "n_present", "frequency"])


def omitted_elements(manifest: pd.DataFrame) -> pd.DataFrame:
    m = prepare_manifest(manifest)
    m = m[(m.generation_status == "success") & (m.chemical_outcome != UNEVALUABLE)]
    rows = []
    for (camp, sid), g in m.groupby(["campaign", "system_id"]):
        cnt: dict[str, int] = {}
        for u in g.missing_elements:
            for el in [x for x in u.split(";") if x]:
                cnt[el] = cnt.get(el, 0) + 1
        for rank, (el, c) in enumerate(sorted(cnt.items(), key=lambda kv: -kv[1]), 1):
            rows.append({"campaign": camp, "system_id": sid, "element": el, "n_omitted": c, "fraction_of_evaluable": c / len(g), "rank": rank})
    return pd.DataFrame(rows, columns=["campaign", "system_id", "element", "n_omitted", "fraction_of_evaluable", "rank"])


def composition_diagnostics(manifest: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(distinct compositions, atomic-fraction summary, num_atoms histogram, n_distinct_elements histogram)."""
    m = prepare_manifest(manifest)
    m = m[(m.generation_status == "success") & (m.chemical_outcome != UNEVALUABLE)].copy()
    comps, fracs, nat, nel = [], [], [], []
    for (camp, sid), g in m.groupby(["campaign", "system_id"]):
        comps.append({"campaign": camp, "system_id": sid, "n_evaluable": len(g), "n_distinct_reduced_formulas": int(g.reduced_formula.nunique()),
                      "n_distinct_exact_system_reduced_formulas": int(g[g.chemical_outcome == EXACT].reduced_formula.nunique())})
        parsed = [json.loads(c) for c in g.composition]
        for el in SYSTEMS[sid]["elements"]:
            f = np.array([(p.get(el, 0) / sum(p.values())) for p in parsed])
            fracs.append({"campaign": camp, "system_id": sid, "element": el, "n": len(f), "mean": f.mean(), "std": f.std(),
                          "min": f.min(), "q25": np.quantile(f, .25), "median": np.median(f), "q75": np.quantile(f, .75), "max": f.max(),
                          "fraction_zero": float((f == 0).mean())})
        for n, c in g.num_atoms.value_counts().sort_index().items():
            nat.append({"campaign": camp, "system_id": sid, "num_atoms": int(n), "count": int(c)})
        ne = g.generated_elements.apply(lambda x: len([y for y in x.split(";") if y]))
        for n, c in ne.value_counts().sort_index().items():
            nel.append({"campaign": camp, "system_id": sid, "n_distinct_elements": int(n), "count": int(c)})
    return pd.DataFrame(comps), pd.DataFrame(fracs), pd.DataFrame(nat), pd.DataFrame(nel)
