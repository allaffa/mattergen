#!/usr/bin/env python
"""Write manuscript-ready E4/E5 sections from actual numerical outputs."""
from pathlib import Path

import json
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
E4 = REPO / "experiments" / "E4_joint_physical_conditioning"
E5 = REPO / "experiments" / "E5_generative_quality"
OUT = E4 / "reports" / "manuscript_sections.md"


def main() -> None:
    m = pd.read_csv(E4 / "metrics" / "joint_success_curves.csv")
    c = pd.read_csv(E4 / "metrics" / "chemical_effect.csv")
    u = pd.read_csv(E5 / "metrics" / "uniqueness_exhaustive.csv")
    all_d = pd.read_csv(E5 / "metrics" / "diversity.csv")
    d = all_d.query("group_type == 'complete'")
    n_matched = len(all_d.query("group_type == 'matched_formula'"))
    pooled = m.groupby(["kind", "tolerance"]).apply(
        lambda x: pd.Series({"joint": (x.joint_success * x.n_requested).sum() / x.n_requested.sum()})
    ).reset_index()
    half = pooled[(pooled.kind == "relative") & (pooled.tolerance == 0.5)].joint.iloc[0]
    weighted_u = u.groupby("campaign").apply(lambda g: g.distinct.sum() / g.valid.sum())
    lines = [
        "# Proposed manuscript text",
        "",
        "## 5.5 — Joint Physical Conditioning",
        "",
        f"Across the complete C3 campaign, joint chemical and force success at a 50% relative force-error tolerance was {100 * half:.1f}%. "
        f"Adding force conditioning changed exact chemical fidelity by a median {100 * c.delta_difference.median():+.1f} percentage points; "
        f"{int(c.supported.sum())} of {len(c)} system/target comparisons excluded zero from their uncertainty interval. "
        "The force-only C4 campaign is interpreted descriptively rather than as a chemistry-matched ablation because its composition distribution is unrestricted.",
        "",
        "The 0.01 eV/Å target remains extrapolation. For the in-distribution targets, DFT agrees with the MLIP ensemble closely enough to confirm the force-control trends; "
        "random DFT sampling was conditional on exact chemistry and structural validity.",
        "",
        "## 5.6 — Generative Quality and Structural Diversity",
        "",
        f"The E5 analysis compared {n_matched} "
        "matched composition/atom-count groups. The median complete-population fingerprint diversity was "
        f"{d['median'].median():.3f}. Sample-weighted uniqueness was "
        f"{u.loc[u.tolerance == 'default', 'distinct'].sum() / u.loc[u.tolerance == 'default', 'valid'].sum():.3f}; "
        f"the corresponding values for C1, C2 and lowest-force C3 are {weighted_u['C1b_mattergen_nomask']:.3f}, "
        f"{weighted_u['C2b_chemforcegen_nomask']:.3f} and {weighted_u['C3low_chemforcegen_nomask']:.3f}. "
        "Diversity and uniqueness are controlled separately from chemical composition so that broad stoichiometric variation is not mistaken for structural diversity.",
        "",
        "Instantaneous configurational novelty is not evidence for a new stable phase. C1 is used as the common generative reference; "
        "an exhaustive search of OMat24 was not performed, and no exhaustive training-corpus novelty claim is made. "
        "C4 contributes no common-reference novelty cells because none of its generated element sets matched the C1 reference "
        "formula and atom-count groups; this is a limitation of the reference search, not evidence of 100% novelty.",
        "",
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
