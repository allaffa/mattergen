"""Aggregation of results across independent workers, tables, and numerical artifacts for E1."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd

from . import store
from .chem import SYSTEMS, UNEVALUABLE
from .metrics import macro_bootstrap, newcombe_difference, pooled_row, summarize
from .plan import sample_id


def expected_samples(cfg: dict, plan_rows: list[dict], campaigns: list[str]) -> list[dict]:
    out = []
    for c in campaigns:
        for r in plan_rows:
            out.append({"sample_id": sample_id(cfg["plan_id"], c, r["system_id"], int(r["index"])), "campaign": c, "system_id": r["system_id"], "plan": r})
    return out


def build_full_manifest(results_root: Path, cfg: dict, plan_rows: list[dict], campaigns: list[str]) -> tuple[pd.DataFrame, dict]:
    """Aggregate every worker's committed batches; each planned sample gets exactly one row (placeholder if not completed)."""
    rows = store.collect_manifest_rows(results_root, campaigns, sorted({r["system_id"] for r in plan_rows}))
    exp = expected_samples(cfg, plan_rows, campaigns)
    audit = store.audit_manifest(rows, [e["sample_id"] for e in exp])
    uniq = {r["sample_id"]: r for r in store.unique_rows(rows)}
    full = []
    for e in exp:
        if e["sample_id"] in uniq:
            full.append(uniq[e["sample_id"]])
        else:
            p = e["plan"]
            row = {k: None for k in store.MANIFEST_COLUMNS}
            row.update(sample_id=e["sample_id"], campaign=e["campaign"], system_id=e["system_id"], requested_system=SYSTEMS[e["system_id"]]["label"],
                       num_atoms_requested=p["num_atoms"], seed=p["seed"], batch_index=p["batch_index"], batch_seed=p["batch_seed"],
                       index_in_batch=p["index_in_batch"], **store.failed_row_fields("not_completed"))
            row["generation_status"] = "not_completed"
            full.append(row)
    return pd.DataFrame(full, columns=store.MANIFEST_COLUMNS), audit


def requested_counts(plan_rows: list[dict], campaigns: list[str]) -> dict[tuple[str, str], int]:
    out: dict[tuple[str, str], int] = {}
    for c in campaigns:
        for r in plan_rows:
            out[(c, r["system_id"])] = out.get((c, r["system_id"]), 0) + 1
    return out


# ----------------------------------------------------------------------------- tables
def _pct(x: float) -> float:
    return 100.0 * x


def fidelity_table(s: pd.DataFrame, manifest: pd.DataFrame, camp_a: str, camp_b: str, n_boot: int = 4000) -> pd.DataFrame:
    """Numerical publication table: per system, pooled, and equally weighted average (percent)."""
    rows = []

    def one(label, sid, ra, rb, extra=None):
        d, lo, hi = newcombe_difference(int(ra["n_exact"]), int(ra["n_requested"]), int(rb["n_exact"]), int(rb["n_requested"]))
        row = {
            "system_id": sid, "system": label,
            "n_requested_a": int(ra["n_requested"]), "n_exact_a": int(ra["n_exact"]), "rate_a_pct": _pct(ra["exact_rate"]), "ci_lo_a_pct": _pct(ra["exact_ci_lo"]), "ci_hi_a_pct": _pct(ra["exact_ci_hi"]),
            "n_requested_b": int(rb["n_requested"]), "n_exact_b": int(rb["n_exact"]), "rate_b_pct": _pct(rb["exact_rate"]), "ci_lo_b_pct": _pct(rb["exact_ci_lo"]), "ci_hi_b_pct": _pct(rb["exact_ci_hi"]),
            "diff_pp": _pct(d), "diff_ci_lo_pp": _pct(lo), "diff_ci_hi_pp": _pct(hi), "ci_method": "Wilson score (difference: Newcombe hybrid score)",
        }
        if extra:
            row.update(extra)
        rows.append(row)

    for sid in SYSTEMS:
        ra = s[(s.campaign == camp_a) & (s.system_id == sid)]
        rb = s[(s.campaign == camp_b) & (s.system_id == sid)]
        if ra.empty or rb.empty:
            continue
        one(SYSTEMS[sid]["label"], sid, ra.iloc[0], rb.iloc[0])
    one("Overall (pooled)", "ALL", pd.Series(pooled_row(s, camp_a)), pd.Series(pooled_row(s, camp_b)))
    mb = macro_bootstrap(s, manifest, camp_a, camp_b, n_boot=n_boot)
    if mb:
        rows.append({
            "system_id": "MACRO", "system": "Overall (equal-weighted mean)",
            "n_requested_a": int(s[s.campaign == camp_a].n_requested.sum()), "n_exact_a": int(s[s.campaign == camp_a].n_exact.sum()),
            "rate_a_pct": _pct(mb[camp_a]["rate"]), "ci_lo_a_pct": _pct(mb[camp_a]["lo"]), "ci_hi_a_pct": _pct(mb[camp_a]["hi"]),
            "n_requested_b": int(s[s.campaign == camp_b].n_requested.sum()), "n_exact_b": int(s[s.campaign == camp_b].n_exact.sum()),
            "rate_b_pct": _pct(mb[camp_b]["rate"]), "ci_lo_b_pct": _pct(mb[camp_b]["lo"]), "ci_hi_b_pct": _pct(mb[camp_b]["hi"]),
            "diff_pp": _pct(mb["diff"]["rate"]), "diff_ci_lo_pp": _pct(mb["diff"]["lo"]), "diff_ci_hi_pp": _pct(mb["diff"]["hi"]),
            "ci_method": f"percentile bootstrap over configurations within systems ({n_boot} resamples)",
        })
    return pd.DataFrame(rows)


def _tex_escape(t: str) -> str:
    return t.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


def _fmt_rate(p, lo, hi):
    return f"{p:.1f} [{lo:.1f}, {hi:.1f}]"


def _fmt_diff(d, lo, hi):
    return f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def write_fidelity_tables(t: pd.DataFrame, out_csv: Path, out_tex: Path, name_a: str, name_b: str, caption: str, label: str) -> None:
    t.to_csv(out_csv, index=False)
    header = ["Chemical system", f"{name_a} exact fidelity (\\%)", f"{name_b} exact fidelity (\\%)", "Difference (percentage points)"]
    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\caption{" + caption.replace("_", r"\_") + "}", rf"\label{{{label}}}",
             r"\begin{tabular}{lccc}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for _, r in t.iterrows():
        if r.system_id == "ALL":
            lines.append(r"\midrule")
        name = _tex_escape(r.system).replace("-", "--")
        lines.append(f"{name} & {_fmt_rate(r.rate_a_pct, r.ci_lo_a_pct, r.ci_hi_a_pct)} & {_fmt_rate(r.rate_b_pct, r.ci_lo_b_pct, r.ci_hi_b_pct)} & {_fmt_diff(r.diff_pp, r.diff_ci_lo_pp, r.diff_ci_hi_pp)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out_tex.write_text("\n".join(lines) + "\n")


DIAG_COLS = ["campaign", "system", "n_requested", "n_generated", "n_generation_failures", "n_not_completed", "n_structurally_valid", "n_chemically_evaluable",
             "n_exact", "n_missing_only", "n_unwanted_only", "n_missing_and_unwanted", "n_unevaluable_or_failed",
             "exact_rate", "exact_ci_lo", "exact_ci_hi", "exact_rate_conditional", "exact_cond_ci_lo", "exact_cond_ci_hi"]


def write_diagnostic_tables(s: pd.DataFrame, out_csv: Path, out_tex: Path, caption: str, label: str) -> None:
    s.to_csv(out_csv, index=False)
    cols = ["n_requested", "n_generated", "n_generation_failures", "n_not_completed", "n_structurally_valid", "n_chemically_evaluable", "n_exact", "n_missing_only", "n_unwanted_only", "n_missing_and_unwanted"]
    short = ["Req.", "Gen.", "Fail", "Not done", "Valid", "Eval.", "Exact", "Miss.", "Unw.", "Both"]
    lines = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\caption{" + caption.replace("_", r"\_") + "}", rf"\label{{{label}}}",
             r"\begin{tabular}{ll" + "r" * len(cols) + r"}", r"\toprule", "Campaign & System & " + " & ".join(short) + r" \\", r"\midrule"]
    prev = None
    for _, r in s.sort_values(["campaign", "system_id"]).iterrows():
        if prev is not None and r.campaign != prev:
            lines.append(r"\midrule")
        prev = r.campaign
        lines.append(f"{_tex_escape(r.campaign)} & {_tex_escape(r.system).replace('-', '--')} & " + " & ".join(str(int(r[c])) for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    out_tex.write_text("\n".join(lines) + "\n")
