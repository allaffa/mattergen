#!/usr/bin/env python
"""E5 structural descriptors, uniqueness, novelty and diversity."""
from __future__ import annotations

import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[3]
E4_COMMON = REPO / "experiments" / "E4_joint_physical_conditioning" / "scripts"
sys.path.insert(0, str(E4_COMMON))
from common import (  # noqa: E402
    E1,
    E3,
    distribution_distance,
    pairwise_diversity,
    periodic_descriptor,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs" / "e5_config.json").read_text())
METRICS, FIGURES, TABLES = ROOT / "metrics", ROOT / "figures", ROOT / "tables"
TARGETS = {
    "C3low_chemforcegen_nomask": 0.01,
    "C3f010_chemforcegen_nomask": 0.1,
    "C3f050_chemforcegen_nomask": 0.5,
    "C3f100_chemforcegen_nomask": 1.0,
    "C3f200_chemforcegen_nomask": 2.0,
}
C4_TARGETS = {
    "C4f001_force_only": 0.01,
    "C4f010_force_only": 0.1,
    "C4f050_force_only": 0.5,
    "C4f100_force_only": 1.0,
    "C4f200_force_only": 2.0,
}
# Bump when grouping/matching semantics change so cached metrics are recomputed.
CACHE_VERSION = 3


def sources(campaigns: dict[str, tuple[Path, Path]]) -> pd.DataFrame:
    parts = []
    for campaign, (manifest, root) in campaigns.items():
        data = pd.read_csv(manifest)
        data = data[data.campaign == campaign].copy()
        data["root"] = str(root)
        parts.append(data)
    return pd.concat(parts, ignore_index=True)


def read_file(path: str) -> list[tuple[str, np.ndarray, dict]]:
    import ase.io

    p = Path(path)
    out = []
    for atoms in ase.io.read(p, index=":", format="extxyz"):
        descriptor, meta = periodic_descriptor(atoms, CONFIG["descriptor"]["rdf_bins"], CONFIG["descriptor"]["rdf_cutoff"])
        out.append((atoms.info["sample_id"], descriptor, meta))
    return out


def extract_descriptors(manifest: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    groups = manifest[["structure_path", "root"]].drop_duplicates().dropna()
    args = [(Path(root) / path) for path, root in groups.itertuples(index=False, name=None)]
    with ProcessPoolExecutor(16) as pool:
        rows = [row for part in pool.map(read_file, [str(path) for path in args]) for row in part]
    ids = [r[0] for r in rows]
    descriptors = np.stack([r[1] for r in rows])
    meta = pd.DataFrame([r[2] | {"sample_id": r[0]} for r in rows])
    # Manifest already contains the requested/actual atom count. Keep that authoritative value.
    result = manifest.merge(meta.drop(columns=["num_atoms"]), on="sample_id", validate="1:1")
    order = result.sample_id.tolist()
    position = {sid: i for i, sid in enumerate(ids)}
    descriptors = descriptors[[position[sid] for sid in order]]
    return result, descriptors


def _same_structure(a, b, ltol=0.1, stol=0.2, angle_tol=5.0) -> bool:
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.io.ase import AseAtomsAdaptor
    matcher = StructureMatcher(ltol=ltol, stol=stol, angle_tol=angle_tol, primitive_cell=True, scale=True)
    return matcher.fit(AseAtomsAdaptor.get_structure(a), AseAtomsAdaptor.get_structure(b))


def _atoms_for_row(table: pd.DataFrame, index: int, cache: dict) -> tuple:
    import ase.io

    row = table.iloc[index]
    key = str(Path(row["root"]) / row["structure_path"])
    if key not in cache:
        cache[key] = ase.io.read(key, index=":", format="extxyz")
    return cache[key][int(row["structure_frame"])]


_DUPLICATE_TABLE = None
_DUPLICATE_ATOMS = {}


def _init_duplicate_worker(table: pd.DataFrame) -> None:
    global _DUPLICATE_TABLE, _DUPLICATE_ATOMS
    _DUPLICATE_TABLE = table
    _DUPLICATE_ATOMS = {}


def _duplicate_worker(args) -> list[dict]:
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.io.ase import AseAtomsAdaptor

    mode, labels, idx, tol = args
    table = _DUPLICATE_TABLE
    assert table is not None
    matcher = StructureMatcher(
        ltol=tol["ltol"], stol=tol["stol"], angle_tol=tol["angle_tol"],
        primitive_cell=True, scale=True,
    )
    structures = {}

    def structure(index: int):
        if index not in structures:
            structures[index] = AseAtomsAdaptor.get_structure(
                _atoms_for_row(table, index, _DUPLICATE_ATOMS)
            )
        return structures[index]

    represented = []
    campaigns_of = []
    duplicates = 0
    for i in idx:
        found = None
        for k, candidate in enumerate(represented):
            if matcher.fit(structure(int(i)), structure(candidate)):
                found = k
                break
        if found is None:
            represented.append(int(i))
            campaigns_of.append({table.iloc[int(i)].campaign})
        else:
            duplicates += 1
            campaigns_of[found].add(table.iloc[int(i)].campaign)
    if mode == "within":
        campaign, sid, formula, natoms = labels
        return [{
            "campaign": campaign, "system_id": sid, "formula": formula, "num_atoms": natoms,
            "valid": len(idx), "distinct": len(represented), "duplicates": duplicates,
            "uniqueness": len(represented) / len(idx), "tolerance": tol["name"],
        }]
    # Count distinct structures shared by each campaign pair, independent of input order.
    shared = {}
    for members in campaigns_of:
        for pair in combinations(sorted(members), 2):
            shared[pair] = shared.get(pair, 0) + 1
    by_campaign = {}
    for i in idx:
        by_campaign.setdefault(table.iloc[int(i)].campaign, []).append(int(i))
    chem, formula, natoms = labels
    rows = []
    for a, b in combinations(sorted(by_campaign), 2):
        ia, ib = by_campaign[a], by_campaign[b]
        hits = np.array([[matcher.fit(structure(i), structure(j)) for j in ib] for i in ia])
        rows.append({
            "chemical_system": chem, "formula": formula, "num_atoms": natoms,
            "campaign_a": a, "campaign_b": b, "n_a": len(ia), "n_b": len(ib),
            "n_a_with_match": int(hits.any(axis=1).sum()), "n_b_with_match": int(hits.any(axis=0).sum()),
            "n_cross_pairs": int(hits.sum()), "n_shared_structures": shared.get((a, b), 0),
            "tolerance": tol["name"],
        })
    return rows


def matching_groups(table: pd.DataFrame, descriptors: np.ndarray) -> pd.DataFrame:
    """Exhaustive Pymatgen uniqueness within compatible campaign/formula/atom-count groups."""
    table = table.reset_index(drop=True)
    work = []
    for labels, idx in table.groupby(
        ["campaign", "system_id", "reduced_formula", "num_atoms"]
    ).groups.items():
        default = next(t for t in CONFIG["matching"]["tolerances"] if t["name"] == "default")
        work.append(("within", labels, np.asarray(list(idx)), default))
    with ProcessPoolExecutor(
        max_workers=32, initializer=_init_duplicate_worker, initargs=(table,)
    ) as pool:
        rows = [row for part in pool.map(_duplicate_worker, work, chunksize=1) for row in part]
    return pd.DataFrame(rows)


_NOVELTY_TABLE = None
_NOVELTY_ATOMS = {}


def _init_novelty_worker(table: pd.DataFrame) -> None:
    global _NOVELTY_TABLE, _NOVELTY_ATOMS
    _NOVELTY_TABLE = table
    _NOVELTY_ATOMS = {}


def _novelty_worker(args) -> dict:
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.io.ase import AseAtomsAdaptor

    campaign, sid, target, formula, natoms, qidx, ridx, tol = args
    table = _NOVELTY_TABLE
    assert table is not None
    matcher = StructureMatcher(
        ltol=tol["ltol"], stol=tol["stol"], angle_tol=tol["angle_tol"],
        primitive_cell=True, scale=True,
    )
    structure_cache = {}

    def structure(index: int):
        if index not in structure_cache:
            structure_cache[index] = AseAtomsAdaptor.get_structure(
                _atoms_for_row(table, index, _NOVELTY_ATOMS)
            )
        return structure_cache[index]

    matched = 0
    for qi in qidx:
        if any(matcher.fit(structure(int(qi)), structure(int(ri))) for ri in ridx):
            matched += 1
    return {
        "campaign": campaign,
        "system_id": sid,
        "target": target,
        "formula": formula,
        "num_atoms": natoms,
        "n_queries": len(qidx),
        "n_searched": len(qidx) if len(ridx) else 0,
        "n_matched_reference": matched,
        "novelty": 1 - matched / len(qidx) if len(qidx) and len(ridx) else np.nan,
        "tolerance": tol["name"],
        "reference": "C1 deterministic E1 MatterGen",
    }


def novelty(table: pd.DataFrame, descriptors: np.ndarray) -> pd.DataFrame:
    """Exhaustive exact novelty within compatible formula/atom-count C1 groups.

    The descriptor shortlist was intentionally not retained after its recall test:
    `StructureMatcher(scale=True)` accepts equivalent strained/scaled cells that a
    local-environment fingerprint can place far apart.
    """
    table = table.reset_index(drop=True)
    reference = table[table.campaign == "C1b_mattergen_nomask"]
    query = table[table.campaign != "C1b_mattergen_nomask"]
    work = []
    for tol in CONFIG["matching"]["tolerances"]:
        for (campaign, sid, target, chem, formula, natoms), qidx in query.groupby(
            ["campaign", "system_id", "force_target", "chem_key", "reduced_formula", "num_atoms"], dropna=False
        ).groups.items():
            ridx = reference[
                (reference.reduced_formula == formula) & (reference.num_atoms == natoms)
                & (reference.chem_key == chem)
            ].index.to_numpy()
            work.append(
                (
                    campaign, sid, target, formula, natoms, np.asarray(list(qidx)),
                    ridx, tol,
                )
            )
    with ProcessPoolExecutor(
        max_workers=32, initializer=_init_novelty_worker, initargs=(table,)
    ) as pool:
        rows = list(pool.map(_novelty_worker, work, chunksize=1))
    return pd.DataFrame(rows)


def cross_campaign_duplicates(table: pd.DataFrame, descriptors: np.ndarray) -> pd.DataFrame:
    table = table.reset_index(drop=True)
    work = []
    for labels, idx in table.groupby(
        ["chem_key", "reduced_formula", "num_atoms"]
    ).groups.items():
        default = next(t for t in CONFIG["matching"]["tolerances"] if t["name"] == "default")
        work.append(("cross", labels, np.asarray(list(idx)), default))
    with ProcessPoolExecutor(
        max_workers=32, initializer=_init_duplicate_worker, initargs=(table,)
    ) as pool:
        rows = [row for part in pool.map(_duplicate_worker, work, chunksize=1) for row in part]
    columns = [
        "chemical_system", "formula", "num_atoms", "campaign_a", "campaign_b",
        "n_a", "n_b", "n_a_with_match", "n_b_with_match", "n_cross_pairs",
        "n_shared_structures", "tolerance",
    ]
    return pd.DataFrame(rows, columns=columns)


def novelty_recall(table: pd.DataFrame, descriptors: np.ndarray) -> pd.DataFrame:
    """Validate approximate C1 candidate retrieval against exhaustive same-group StructureMatcher."""
    table = table.reset_index(drop=True)
    reference = table[table.campaign == "C1b_mattergen_nomask"]
    query = table[table.campaign != "C1b_mattergen_nomask"]
    x = StandardScaler().fit_transform(descriptors)
    atom_cache, rows = {}, []
    for tol in CONFIG["matching"]["tolerances"]:
        rng = np.random.default_rng(20261227)
        sampled = 0
        exhaustive_matches = 0
        retrieved_matches = 0
        false_negative = 0
        for (campaign, sid, target), group in query.groupby(
            ["campaign", "system_id", "force_target"], dropna=False
        ):
            qidx = np.asarray(list(group.index))
            take = min(10, len(qidx))
            for qi in qidx[rng.choice(len(qidx), take, replace=False)]:
                row = table.iloc[qi]
                ridx = reference[
                    (reference.chem_key == row.chem_key)
                    & (reference.reduced_formula == row.reduced_formula)
                    & (reference.num_atoms == row.num_atoms)
                ].index.to_numpy()
                if not len(ridx):
                    continue
                sampled += 1
                atoms_q = _atoms_for_row(table, int(qi), atom_cache)
                exact = []
                distance = np.linalg.norm(x[ridx] - x[qi], axis=1)
                for ri in ridx:
                    if _same_structure(
                        atoms_q,
                        _atoms_for_row(table, int(ri), atom_cache),
                        tol["ltol"],
                        tol["stol"],
                        tol["angle_tol"],
                    ):
                        exact.append(int(ri))
                if not exact:
                    continue
                exhaustive_matches += 1
                close = set(
                    ridx[
                        np.argsort(distance)[: CONFIG["matching"]["candidate_neighbors"]]
                    ].astype(int)
                )
                found = any(int(ri) in close and np.linalg.norm(x[int(ri)] - x[int(qi)]) <= CONFIG[
                    "matching"
                ]["candidate_standardized_radius"] for ri in exact)
                if found:
                    retrieved_matches += 1
                else:
                    false_negative += 1
        rows.append(
            {
                "tolerance": tol["name"],
                "n_queries_with_reference_group": sampled,
                "n_exhaustive_matches": exhaustive_matches,
                "n_retrieved_matches": retrieved_matches,
                "false_negatives": false_negative,
                "recall": retrieved_matches / exhaustive_matches if exhaustive_matches else np.nan,
            }
        )
    return pd.DataFrame(rows)


def diversity(table: pd.DataFrame, descriptors: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    x = StandardScaler().fit_transform(descriptors)
    rows, distance_rows = [], []
    grouping = [
        # C4 chemistry is unrestricted, so its complete population is pooled per target.
        (["campaign", "diversity_group", "force_target"], "complete"),
        (["campaign", "system_id", "reduced_formula", "num_atoms", "force_target"], "matched_formula"),
    ]
    for keys, group_type in grouping:
        for labels, idx in table.groupby(keys, dropna=False).groups.items():
            idx = np.asarray(list(idx))
            if len(idx) < 5:
                continue
            rec = dict(zip(keys, labels))
            metric = pairwise_diversity(x[idx], CONFIG["descriptor"]["pair_sample_size"])
            rows.append({
                "campaign": rec["campaign"],
                "system_id": rec.get("system_id", rec.get("diversity_group")),
                "formula": rec.get("reduced_formula", ""),
                "num_atoms": rec.get("num_atoms", np.nan),
                "target": rec["force_target"], "group_type": group_type, **metric,
            })
    force = table[(table.campaign.str.startswith("C3")) & table.system_id.notna()]
    for sid, group in force.groupby("system_id"):
        scaled = StandardScaler().fit_transform(descriptors[group.index.to_numpy()])
        grouped = {t: np.asarray(list(ix)) for t, ix in group.groupby("force_target").groups.items()}
        for ta, ia in grouped.items():
            va = scaled[[group.index.get_loc(i) for i in ia]]
            for tb, ib in grouped.items():
                vb = scaled[[group.index.get_loc(i) for i in ib]]
                distance_rows.append({"system_id": sid, "target_a": ta, "target_b": tb,
                                      "energy_distance": distribution_distance(va, vb, 512)})
    diversity_columns = [
        "campaign", "system_id", "formula", "num_atoms", "target", "group_type", "n", "n_pairs",
        "mean", "median", "q90", "nearest_mean",
    ]
    distance_columns = ["system_id", "target_a", "target_b", "energy_distance"]
    return (
        pd.DataFrame(rows, columns=diversity_columns),
        pd.DataFrame(distance_rows, columns=distance_columns),
    )


def figures(table: pd.DataFrame, descriptors: np.ndarray, diversity_table: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid", context="paper")
    base = diversity_table.groupby(["campaign", "system_id", "target"], dropna=False).median(numeric_only=True).reset_index()
    c3 = table[table.campaign.str.startswith("C3")].copy()
    if len(c3):
        grouped = c3.groupby(["system_id", "force_target"]).sample_id.nunique().reset_index(name="n")
        plt.figure(figsize=(8, 5))
        sns.heatmap(grouped.pivot(index="system_id", columns="force_target", values="n"), annot=True, fmt="d", cmap="viridis")
        plt.tight_layout()
        plt.savefig(FIGURES / "E5_2_sample_heatmap.pdf")
        plt.savefig(FIGURES / "E5_2_sample_heatmap.png", dpi=300)
        plt.close()
    c = table[(table.campaign.str.startswith("C3")) & table.system_id.notna()]
    for sid, g in c.groupby("system_id"):
        if len(g) < 5:
            continue
        x = StandardScaler().fit_transform(descriptors[g.index.to_numpy()])
        xy = PCA(n_components=2, random_state=CONFIG["descriptor"]["pca_seed"]).fit_transform(x)
        plt.figure(figsize=(6, 5))
        sc = plt.scatter(xy[:, 0], xy[:, 1], c=g.force_target, s=8, alpha=0.55, cmap="viridis")
        plt.colorbar(sc, label="target force (eV/Å)")
        plt.title(f"{sid}: structural fingerprints")
        plt.tight_layout()
        plt.savefig(FIGURES / f"E5_3_pca_{sid}.png", dpi=300)
        plt.savefig(FIGURES / f"E5_3_pca_{sid}.pdf")
        plt.close()
    representative = ["M1", "M4", "M5", "M8"]
    for metric in ("dmin_over_radii", "volume_per_atom", "coordination_mean"):
        fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharey=False)
        for ax, sid in zip(axes.flat, representative):
            g = c[c.system_id == sid]
            sns.boxplot(g, x="force_target", y=metric, showfliers=False, ax=ax)
            ax.set_title(sid)
            ax.set_xlabel("force target (eV/Å)")
        fig.tight_layout()
        fig.savefig(FIGURES / f"E5_4_{metric}.pdf")
        fig.savefig(FIGURES / f"E5_4_{metric}.png", dpi=300)
        plt.close(fig)

    distances = pd.read_csv(METRICS / "force_target_distances.csv")
    for sid, g in distances.groupby("system_id"):
        p = g.pivot(index="target_a", columns="target_b", values="energy_distance")
        plt.figure(figsize=(5, 4))
        sns.heatmap(p.sort_index().sort_index(axis=1), annot=True, fmt=".2f", cmap="magma")
        plt.title(f"{sid}: descriptor distribution distance")
        plt.tight_layout()
        plt.savefig(FIGURES / f"E5_5_distance_{sid}.pdf")
        plt.savefig(FIGURES / f"E5_5_distance_{sid}.png", dpi=300)
        plt.close()


def load_or_extract_descriptors(
    valid: pd.DataFrame, descriptor_path: Path, fingerprint_path: Path
) -> tuple[pd.DataFrame, np.ndarray]:
    """Reuse cached per-sample descriptors only if they cover exactly the current valid samples."""
    if descriptor_path.exists() and fingerprint_path.exists():
        cached = pd.read_csv(descriptor_path)
        saved = np.load(fingerprint_path, allow_pickle=True)
        if (
            "descriptor_config" in saved.files
            and json.loads(str(saved["descriptor_config"])) == CONFIG["descriptor"]
            and np.array_equal(cached.sample_id.to_numpy(), saved["sample_id"])
            and len(cached) == len(valid)
            and set(cached.sample_id) == set(valid.sample_id)
        ):
            meta = cached[["sample_id", *(c for c in cached.columns if c not in valid.columns)]]
            merged = valid.merge(meta, on="sample_id", validate="1:1")
            position = {sid: i for i, sid in enumerate(saved["sample_id"])}
            return merged, saved["descriptors"][[position[sid] for sid in merged.sample_id]]
        print("E5 descriptor cache does not match current manifests/config; recomputing")
    valid, x = extract_descriptors(valid)
    valid.to_csv(descriptor_path, index=False)
    np.savez_compressed(
        fingerprint_path, descriptors=x, sample_id=valid.sample_id.to_numpy(),
        descriptor_config=json.dumps(CONFIG["descriptor"], sort_keys=True),
    )
    return valid, x


def representative_structures(table: pd.DataFrame, descriptors: np.ndarray) -> pd.DataFrame:
    from ase.visualize.plot import plot_atoms

    x = StandardScaler().fit_transform(descriptors)
    out, cache = [], {}
    for sid in ("M1", "M4", "M5", "M8"):
        for target in sorted(TARGETS.values()):
            idx = np.asarray(
                table[(table.system_id == sid) & (table.force_target == target)
                      & table.campaign.str.startswith("C3")].index
            )
            if not len(idx):
                continue
            local = x[idx]
            chosen = idx[np.argmin(np.linalg.norm(local - local.mean(axis=0), axis=1))]
            row = table.iloc[chosen]
            atoms = _atoms_for_row(table, chosen, cache)
            fig, ax = plt.subplots(figsize=(3.5, 3.5))
            plot_atoms(atoms, ax, rotation="15x,20y,10z", radii=0.35)
            ax.set_axis_off()
            fig.tight_layout()
            stem = FIGURES / f"E5_6_{sid}_{target:g}_{row.sample_id}"
            fig.savefig(str(stem) + ".png", dpi=300)
            fig.savefig(str(stem) + ".pdf")
            plt.close(fig)
            out.append(row[["sample_id", "campaign", "system_id", "force_target",
                           "num_atoms", "volume_per_atom", "dmin_over_radii"]])
    return pd.DataFrame(out)


def main() -> None:
    for p in (METRICS, FIGURES, TABLES):
        p.mkdir(parents=True, exist_ok=True)
    c1_manifest = E1 / "analysis_corrected_v1" / "sample_manifest_c1.csv"
    c2_manifest = E1 / "analysis_corrected_v1" / "sample_manifest.csv"
    c3_manifest = E3 / "analysis_corrected_v1" / "sample_manifest.csv"
    c4_manifest = ROOT.parent / "E4_joint_physical_conditioning" / "manifests" / "sample_manifest.csv"
    campaigns = {
        "C1b_mattergen_nomask": (c1_manifest, E1),
        "C2b_chemforcegen_nomask": (c2_manifest, E1),
        **{c: (c3_manifest, E3) for c in TARGETS},
    }
    if c4_manifest.exists():
        campaigns |= {c: (c4_manifest, ROOT.parent / "E4_joint_physical_conditioning") for c in C4_TARGETS}
    available = {k: v for k, v in campaigns.items() if v[0].exists()}
    missing = set(campaigns) - set(available)
    if missing:
        print("waiting/limited, no structures for:", sorted(missing))
    table = sources(available)
    c4 = table.campaign.str.startswith("C4")
    table.loc[c4, "system_id"] = table.loc[c4, "generated_system"].fillna("other")
    table["chem_key"] = table.generated_system.fillna("")
    table["diversity_group"] = table.system_id.where(~c4, "ALL")
    table["force_target"] = table.campaign.map({**TARGETS, **C4_TARGETS})
    valid = table[table.structural_valid.astype(bool) & table.structure_frame.ge(0)].copy()
    validity = table.groupby(["campaign", "system_id", "force_target"], dropna=False).agg(
        requested=("sample_id", "size"),
        generated=("generation_status", lambda x: (x == "success").sum()),
        structurally_valid=("structural_valid", lambda x: x.astype(bool).sum()),
    ).reset_index()
    validity["validity_rate"] = validity.structurally_valid / validity.requested
    validity.to_csv(METRICS / "structural_validity.csv", index=False)
    reasons = table[~table.structural_valid.astype(bool)].groupby(
        ["campaign", "system_id", "structural_issues"], dropna=False
    ).size().reset_index(name="n")
    reasons.to_csv(METRICS / "structural_invalidity_reasons.csv", index=False)
    descriptor_path = METRICS / "structural_descriptors.csv"
    fingerprint_path = METRICS / "fingerprints.npz"
    valid, x = load_or_extract_descriptors(valid, descriptor_path, fingerprint_path)
    signature = hashlib.sha256(
        json.dumps(
            [CACHE_VERSION, CONFIG, sorted(valid.sample_id), hashlib.sha256(x.tobytes()).hexdigest()],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    signature_path = METRICS / "cache_signature.txt"
    unique_path, cross_path, novelty_path = (
        METRICS / "uniqueness_exhaustive.csv",
        METRICS / "cross_campaign_duplicates_exhaustive.csv",
        METRICS / "novelty_exhaustive.csv",
    )
    recall_path = METRICS / "novelty_recall.csv"
    diversity_path, distance_path = METRICS / "diversity.csv", METRICS / "force_target_distances.csv"
    artifacts = (unique_path, cross_path, novelty_path, recall_path, diversity_path, distance_path)
    fresh = (
        signature_path.exists()
        and signature_path.read_text().strip() == signature
        and all(path.exists() for path in artifacts)
    )
    if not fresh:
        print("E5 metric cache missing or stale; recomputing all derived metrics")
    if fresh:
        unique, cross, nov, recall = (pd.read_csv(p) for p in (unique_path, cross_path, novelty_path, recall_path))
        div, distance = pd.read_csv(diversity_path), pd.read_csv(distance_path)
    else:
        unique = matching_groups(valid, x)
        unique.to_csv(unique_path, index=False)
        cross = cross_campaign_duplicates(valid, x)
        cross.to_csv(cross_path, index=False)
        nov = novelty(valid, x)
        nov.to_csv(novelty_path, index=False)
        recall = novelty_recall(valid, x)
        recall.to_csv(recall_path, index=False)
        div, distance = diversity(valid, x)
        div.to_csv(diversity_path, index=False)
        distance.to_csv(distance_path, index=False)
        signature_path.write_text(signature + "\n")
    uniqueness = unique[unique.tolerance == "default"].groupby(
        ["campaign", "system_id"]
    ).agg(valid=("valid", "sum"), distinct=("distinct", "sum")).reset_index()
    uniqueness["uniqueness"] = uniqueness.distinct / uniqueness.valid
    novelty_default = nov[nov.tolerance == "default"].groupby(
        ["campaign", "system_id", "target"], dropna=False
    ).agg(
        searched=("n_searched", "sum"), matched=("n_matched_reference", "sum")
    ).reset_index()
    novelty_default["novelty"] = 1 - novelty_default.matched / novelty_default.searched
    div_complete = div[div.group_type == "complete"]
    diversity_summary = div_complete.groupby(["campaign", "system_id"], dropna=False).agg(
        median_diversity=("median", "median"),
        nearest_neighbor_distance=("nearest_mean", "median"),
    ).reset_index().rename(columns={"system_id": "diversity_group"})
    physical = valid.groupby(["campaign", "system_id", "diversity_group", "force_target"], dropna=False).agg(
        median_volume_per_atom=("volume_per_atom", "median"),
        median_min_distance=("dmin", "median"),
        median_coordination=("coordination_mean", "median"),
    ).reset_index()
    consolidated = (
        physical.merge(validity, on=["campaign", "system_id", "force_target"], how="left")
        .merge(uniqueness, on=["campaign", "system_id"], how="left")
        .merge(diversity_summary, on=["campaign", "diversity_group"], how="left")
    )
    campaign_novelty = novelty_default[["campaign", "system_id", "target", "novelty"]]
    consolidated = consolidated.merge(
        campaign_novelty.rename(columns={"target": "force_target"}),
        on=["campaign", "system_id", "force_target"], how="left",
    )
    consolidated.to_csv(TABLES / "e5_campaign_summary.csv", index=False)

    benchmark_campaigns = [
        "C1b_mattergen_nomask",
        "C2b_chemforcegen_nomask",
        "C3low_chemforcegen_nomask",
    ]
    bench = validity[validity.campaign.isin(benchmark_campaigns)].copy()
    u = unique[unique.tolerance == "default"].groupby(
        ["campaign", "system_id"]
    ).agg(valid=("valid", "sum"), distinct=("distinct", "sum")).reset_index()
    u["uniqueness"] = u.distinct / u.valid
    ds = div_complete.groupby(["campaign", "system_id"])["median"].median().reset_index(name="diversity")
    nv = nov[nov.tolerance == "default"].groupby(
        ["campaign", "system_id"]
    ).agg(searched=("n_searched", "sum"), matched=("n_matched_reference", "sum")).reset_index()
    nv["novelty"] = 1 - nv.matched / nv.searched
    bench = bench.merge(u[["campaign", "system_id", "uniqueness"]], on=["campaign", "system_id"], how="left")
    bench = bench.merge(ds, on=["campaign", "system_id"], how="left")
    bench = bench.merge(
        nv[["campaign", "system_id", "searched", "matched", "novelty"]].rename(
            columns={"searched": "novelty_searched", "matched": "novelty_matched"}
        ),
        on=["campaign", "system_id"], how="left",
    )
    bench["novelty"] = bench.novelty.fillna(0)
    bench.to_csv(TABLES / "e5_benchmark_C1_C2_C3low.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    palette = {"C1b_mattergen_nomask": "C0", "C2b_chemforcegen_nomask": "C1", "C3low_chemforcegen_nomask": "C2"}
    for ax, metric, title in zip(axes.flat, ("validity_rate", "uniqueness", "novelty", "diversity"),
                                 ("validity", "uniqueness", "novelty relative to C1", "diversity")):
        sns.pointplot(bench, x="system_id", y=metric, hue="campaign", palette=palette, dodge=0.25, ax=ax)
        ax.set_title(title)
        ax.set_xlabel("")
    axes[0, 0].legend().remove()
    axes[0, 1].legend().remove()
    axes[1, 0].legend().remove()
    fig.tight_layout()
    fig.savefig(FIGURES / "E5_1_benchmark.pdf")
    fig.savefig(FIGURES / "E5_1_benchmark.png", dpi=300)
    plt.close(fig)
    figures(valid, x, div)
    representative_structures(valid, x).to_csv(TABLES / "e5_representative_structures.csv", index=False)
    report = ROOT / "reports" / "E5_report.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# E5 — Generative quality and structural diversity",
        "",
        f"Valid structures analyzed: {len(valid)} of {len(table)} generated samples. Missing campaigns: {sorted(missing) or 'none'}.",
        "",
        "## Descriptors",
        "",
        "Periodic descriptors use a 6 Å radial-distance histogram, cell lengths/angles, volume per atom, "
        "composition fractions and coordination statistics. PCA plots are qualitative; quantitative diversity is "
        "measured by Euclidean distances in standardized descriptor space.",
        "",
        "## Uniqueness",
        "",
        unique.groupby(["campaign", "tolerance"]).agg(
            valid=("valid", "sum"), distinct=("distinct", "sum")
        ).assign(uniqueness=lambda d: d.distinct / d.valid).reset_index().to_markdown(index=False),
        "",
        "At the default matcher, sample-weighted uniqueness is "
        f"{100 * unique[unique.tolerance == 'default'].groupby('campaign').apply(lambda g: g.distinct.sum() / g.valid.sum()).loc['C1b_mattergen_nomask']:.1f}% "
        f"for C1, {100 * unique[unique.tolerance == 'default'].groupby('campaign').apply(lambda g: g.distinct.sum() / g.valid.sum()).loc['C2b_chemforcegen_nomask']:.1f}% "
        f"for C2, and {100 * unique[unique.tolerance == 'default'].groupby('campaign').apply(lambda g: g.distinct.sum() / g.valid.sum()).loc['C3low_chemforcegen_nomask']:.1f}% "
        "for lowest-force C3.",
        "",
        "## Diversity across force targets",
        "",
        div_complete.groupby("campaign").agg(
            samples=("n", "sum"),
            median_descriptor_distance=("median", "median"),
            median_nearest_neighbor=("nearest_mean", "median"),
        ).reset_index().to_markdown(index=False),
        "",
        "## Cross-campaign duplicate and novelty results",
        "",
        f"Exact default-tolerance matching found {int(cross.loc[cross.tolerance == 'default', 'n_shared_structures'].sum())} "
        "distinct structures shared by campaign pairs and "
        f"{int(cross.loc[cross.tolerance == 'default', 'n_cross_pairs'].sum())} matching cross-campaign structure pairs "
        "(each campaign pair counted independently; per-side matched-sample counts are in "
        "`metrics/cross_campaign_duplicates_exhaustive.csv`). The vast majority of generated structures remain distinct.",
        "",
        "## Novelty at the default matching tolerance",
        "",
        novelty_default.groupby("campaign").apply(
            lambda g: pd.Series({
                "searched": g.searched.sum(),
                "matched": g.matched.sum(),
                "novelty": 1 - g.matched.sum() / g.searched.sum()
                if g.searched.sum() else np.nan,
            })
        ).reset_index().to_markdown(index=False),
        "",
        "## Approximate candidate-retrieval validation",
        "",
        recall.to_markdown(index=False),
        "",
        "## Novelty limitation",
        "",
        "Novelty is now exhaustive within compatible C1 formula/atom-count groups: the descriptor shortlist is not used for the "
        "reported novelty because its validation recall was too low. The common reference is C1 restored from the deterministic E1 seed plan. "
        "This is a fair same-seed generative comparison, "
        "not a relaxed Materials Project/Alexandria corpus. The OMat24 novelty search is not exhaustive and no exhaustive "
        "novelty claim is made. C4 is not assigned a novelty result where no C1 reference configuration with the same formula "
        "and atom count exists; that is missing common-reference coverage, not proof of novelty.",
        "",
    ]
    report.write_text("\n".join(lines) + "\n")
    print("E5 valid", len(valid), "missing", sorted(missing), "wrote", ROOT)


if __name__ == "__main__":
    main()
