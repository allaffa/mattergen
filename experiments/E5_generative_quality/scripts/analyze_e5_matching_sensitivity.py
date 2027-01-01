#!/usr/bin/env python
"""Run hash-keyed E5 uniqueness and novelty sensitivity over existing structures."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import ase
import numpy as np
import pandas as pd
import pymatgen
import scipy
from pymatgen.analysis.structure_matcher import ElementComparator, StructureMatcher
from pymatgen.io.ase import AseAtomsAdaptor

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
SCRIPT_PATH = Path(__file__).resolve()
CONFIG_PATH = ROOT / "configs/e5_matching_sensitivity.json"
REFERENCE_CAMPAIGN = "C1b_mattergen_nomask"
GROUP_KEYS = ["campaign", "system_id", "reduced_formula", "num_atoms"]
NOVELTY_KEYS = ["campaign", "system_id", "force_target", "chem_key", "reduced_formula", "num_atoms"]

_WORK_TABLE: pd.DataFrame | None = None
_WORK_ATOMS: dict[str, list] | None = None
_WORK_SETTINGS: dict[str, Any] | None = None


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _atomic_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text())


def _load_table() -> pd.DataFrame:
    config = _load_config()
    path = ROOT / config["descriptor_manifest"]
    table = pd.read_csv(path).reset_index(drop=True)
    expected = config["expected"]
    if len(table) != expected["valid_total"]:
        raise RuntimeError(f"valid structure count changed: {len(table)} != {expected['valid_total']}")
    if table.sample_id.duplicated().any():
        raise RuntimeError("sample IDs are not unique")
    counts = table.groupby("campaign").size().to_dict()
    if counts != expected["campaign_valid"]:
        raise RuntimeError(f"campaign valid counts changed: {counts}")
    required = {
        "sample_id", "campaign", "system_id", "generated_system", "force_target",
        "reduced_formula", "num_atoms", "structure_path", "structure_frame", "root",
        "structural_valid",
    }
    missing_columns = sorted(required - set(table.columns))
    if missing_columns:
        raise RuntimeError(f"descriptor manifest is missing columns: {missing_columns}")
    table["chem_key"] = table["generated_system"].fillna("")
    if not table.structural_valid.astype(bool).all():
        raise RuntimeError("descriptor manifest contains structurally invalid rows")
    table["source_path"] = table.apply(
        lambda row: str(Path(str(row["root"])) / str(row["structure_path"])), axis=1
    )
    manifest_sources = {name: REPO / path for name, path in config["manifest_sources"].items()}
    missing_manifests = [str(path) for path in manifest_sources.values() if not path.exists()]
    if missing_manifests:
        raise RuntimeError(f"missing original manifests: {missing_manifests}")
    original = {
        "C1": pd.read_csv(manifest_sources["C1"]),
        "C2": pd.read_csv(manifest_sources["C2"]),
        "C3": pd.read_csv(manifest_sources["C3"]),
    }
    expected_campaigns = {
        "C1": {"C1b_mattergen_nomask"},
        "C2": {"C2b_chemforcegen_nomask"},
        "C3": set(config["expected"]["campaign_valid"]) & {
            "C3low_chemforcegen_nomask", "C3f010_chemforcegen_nomask", "C3f050_chemforcegen_nomask",
            "C3f100_chemforcegen_nomask", "C3f200_chemforcegen_nomask",
        },
    }
    for source_name, expected_names in expected_campaigns.items():
        source = original[source_name]
        expected_ids = set(source[source.campaign.isin(expected_names)].sample_id)
        actual_ids = set(table[table.campaign.isin(expected_names)].sample_id)
        if actual_ids != expected_ids:
            raise RuntimeError(f"{source_name} valid IDs do not reconcile to the original manifest")
    plan = pd.read_csv(manifest_sources["C4"])
    if sorted(plan["index"].astype(int).unique().tolist()) != list(range(500)):
        raise RuntimeError("C4 sample plan does not cover indices 0-499")
    missing_c4 = set((config["expected"]["known_invalid"]["C4f050_force_only"]))
    c4_ids = set(table[table.campaign.str.startswith("C4")].sample_id)
    if missing_c4 & c4_ids:
        raise RuntimeError("known-invalid C4 sample appears in valid table")
    for campaign, valid_count in config["expected"]["campaign_valid"].items():
        if campaign.startswith("C4"):
            suffixes = set(table[table.campaign == campaign].sample_id.str.extract(r"(\d+)$")[0].astype(int))
            expected_suffixes = set(range(500)) - ({467} if campaign == "C4f050_force_only" else set())
            if suffixes != expected_suffixes:
                raise RuntimeError(f"{campaign} valid index coverage changed")
    return table


def _input_manifest(table: pd.DataFrame) -> dict:
    paths = sorted(table.source_path.unique())
    missing = [path for path in paths if not Path(path).exists()]
    if missing:
        raise RuntimeError(f"missing {len(missing)} source structure files; first: {missing[:5]}")
    identity = table[[
        "sample_id", "campaign", "system_id", "chem_key", "force_target", "reduced_formula",
        "num_atoms", "source_path", "structure_frame",
    ]].to_csv(index=False).encode()
    structure_hashes = {path: _sha256_file(Path(path)) for path in paths}
    checkpoint_paths = sorted({str(p) for p in table.get("checkpoint_path", pd.Series(dtype=str)).dropna() if Path(p).exists()})
    checkpoint_hashes = {path: _sha256_file(Path(path)) for path in checkpoint_paths}
    config = _load_config()
    manifest_hashes = {
        name: _sha256_file(REPO / path)
        for name, path in config["manifest_sources"].items()
    }
    structure_set = json.dumps(sorted(structure_hashes.items()), sort_keys=True).encode()
    checkpoint_set = json.dumps(sorted(checkpoint_hashes.items()), sort_keys=True).encode()
    return {
        "manifest_digest": _sha256_bytes(identity),
        "ordered_ids_digest": _sha256_bytes("\n".join(table.sample_id).encode()),
        "structure_set_digest": _sha256_bytes(structure_set),
        "checkpoint_set_digest": _sha256_bytes(checkpoint_set),
        "structure_files": structure_hashes,
        "checkpoint_files": checkpoint_hashes,
        "source_manifests": manifest_hashes,
        "valid_rows": len(table),
        "requested_rows": _load_config()["expected"]["requested_total"],
        "invalid_sample_ids": _load_config()["expected"]["known_invalid"],
    }


def _setting_hash(config: dict, scale: bool, tolerance: dict, inputs: dict) -> tuple[dict, str]:
    payload = {
        "schema_version": config["schema_version"],
        "code_sha256": _sha256_file(SCRIPT_PATH),
        "config": config,
        "inputs": {
            key: inputs[key]
            for key in (
                "manifest_digest", "ordered_ids_digest", "structure_set_digest",
                "checkpoint_set_digest", "requested_rows", "valid_rows", "invalid_sample_ids",
            )
        },
        "versions": {
            "python": platform.python_version(),
            "pymatgen": getattr(pymatgen, "__version__", "unknown"),
            "ase": ase.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "matcher": {
            **config["matcher"],
            "scale": scale,
            **tolerance,
        },
        "grouping": config["grouping"],
    }
    digest = _sha256_bytes(json.dumps(payload, sort_keys=True).encode())
    return payload, digest


def _init_worker(table: pd.DataFrame, settings: dict) -> None:
    global _WORK_TABLE, _WORK_ATOMS, _WORK_SETTINGS
    _WORK_TABLE = table
    _WORK_ATOMS = {}
    _WORK_SETTINGS = settings


def _structure(index: int):
    import ase.io

    assert _WORK_TABLE is not None and _WORK_ATOMS is not None
    row = _WORK_TABLE.iloc[index]
    path = row.source_path
    if path not in _WORK_ATOMS:
        _WORK_ATOMS[path] = ase.io.read(path, index=":", format="extxyz")
    atoms = _WORK_ATOMS[path][int(row.structure_frame)]
    if str(atoms.info.get("sample_id")) != str(row.sample_id):
        raise RuntimeError(f"sample/frame mismatch: {row.sample_id} at {path}:{row.structure_frame}")
    if len(atoms) != int(row.num_atoms):
        raise RuntimeError(f"atom-count mismatch for {row.sample_id}")
    return AseAtomsAdaptor.get_structure(atoms)


def build_matcher(scale: bool, tolerance: dict[str, Any]) -> StructureMatcher:
    return StructureMatcher(
        ltol=float(tolerance["ltol"]),
        stol=float(tolerance["stol"]),
        angle_tol=float(tolerance["angle_tol"]),
        primitive_cell=True,
        scale=bool(scale),
        attempt_supercell=False,
        allow_subset=False,
        comparator=ElementComparator(),
    )


def _matcher() -> StructureMatcher:
    assert _WORK_SETTINGS is not None
    return build_matcher(bool(_WORK_SETTINGS["scale"]), _WORK_SETTINGS)


def _group_id(kind: str, labels: tuple[Any, ...]) -> str:
    payload = json.dumps([kind, labels], default=str, sort_keys=True).encode()
    return _sha256_bytes(payload)[:20]


def _uniqueness_worker(task: dict) -> dict:
    assert _WORK_TABLE is not None and _WORK_SETTINGS is not None
    indices = [int(i) for i in task["indices"]]
    matcher = _matcher()
    representatives: list[int] = []
    sample_rows: list[dict] = []
    started = time.perf_counter()
    comparisons = 0
    structures: dict[int, Any] = {}
    for index in indices:
        if index not in structures:
            structures[index] = _structure(index)
        matched = False
        matched_index = None
        compared = 0
        for candidate in representatives:
            if candidate not in structures:
                structures[candidate] = _structure(candidate)
            compared += 1
            comparisons += 1
            if matcher.fit(structures[index], structures[candidate]):
                matched = True
                matched_index = candidate
                break
        if not matched:
            matched_index = index
            representatives.append(index)
        row = _WORK_TABLE.iloc[index]
        representative = _WORK_TABLE.iloc[matched_index]
        sample_rows.append({
            "group_id": task["group_id"],
            "sample_id": row.sample_id,
            "representative_sample_id": representative.sample_id,
            "is_representative": not matched,
            "duplicate": matched,
            "representatives_compared": compared,
            "campaign": row.campaign,
            "system_id": row.system_id,
            "reduced_formula": row.reduced_formula,
            "num_atoms": int(row.num_atoms),
            "force_target": row.force_target,
            "scale": bool(_WORK_SETTINGS["scale"]),
            "tolerance": _WORK_SETTINGS["name"],
            "ltol": _WORK_SETTINGS["ltol"],
            "stol": _WORK_SETTINGS["stol"],
            "angle_tol": _WORK_SETTINGS["angle_tol"],
        })
    labels = dict(zip(GROUP_KEYS, task["labels"]))
    group_row = {
        "group_id": task["group_id"],
        **labels,
        "base_group_id": task.get("base_group_id", task["group_id"]),
        "permutation": task.get("permutation", np.nan),
        "force_target": _WORK_TABLE.iloc[indices[0]].force_target,
        "valid": len(indices),
        "distinct": len(representatives),
        "duplicates": len(indices) - len(representatives),
        "singleton_group": len(indices) == 1,
        "uniqueness": len(representatives) / len(indices),
        "pair_comparisons": comparisons,
        "elapsed_seconds": time.perf_counter() - started,
        "scale": bool(_WORK_SETTINGS["scale"]),
        "tolerance": _WORK_SETTINGS["name"],
        "ltol": _WORK_SETTINGS["ltol"],
        "stol": _WORK_SETTINGS["stol"],
        "angle_tol": _WORK_SETTINGS["angle_tol"],
    }
    return {"group": group_row, "samples": sample_rows}


def _novelty_worker(task: dict) -> dict:
    assert _WORK_TABLE is not None and _WORK_SETTINGS is not None
    matcher = _matcher()
    qidx = [int(i) for i in task["query_indices"]]
    ridx = [int(i) for i in task["reference_indices"]]
    structures: dict[int, Any] = {}
    rows: list[dict] = []
    started = time.perf_counter()
    comparisons = 0
    matched = 0
    for query_index in qidx:
        if query_index not in structures:
            structures[query_index] = _structure(query_index)
        reference_id = None
        status = "unsearchable" if not ridx else "unmatched"
        compared = 0
        for reference_index in ridx:
            if reference_index not in structures:
                structures[reference_index] = _structure(reference_index)
            compared += 1
            comparisons += 1
            if matcher.fit(structures[query_index], structures[reference_index]):
                reference_id = _WORK_TABLE.iloc[reference_index].sample_id
                status = "matched"
                matched += 1
                break
        query = _WORK_TABLE.iloc[query_index]
        rows.append({
            "group_id": task["group_id"],
            "sample_id": query.sample_id,
            "campaign": query.campaign,
            "system_id": query.system_id,
            "force_target": query.force_target,
            "reduced_formula": query.reduced_formula,
            "num_atoms": int(query.num_atoms),
            "status": status,
            "reference_sample_id": reference_id,
            "references_available": len(ridx),
            "references_compared": compared,
            "scale": bool(_WORK_SETTINGS["scale"]),
            "tolerance": _WORK_SETTINGS["name"],
            "ltol": _WORK_SETTINGS["ltol"],
            "stol": _WORK_SETTINGS["stol"],
            "angle_tol": _WORK_SETTINGS["angle_tol"],
        })
    labels = dict(zip(NOVELTY_KEYS, task["labels"]))
    searched = len(qidx) if ridx else 0
    unmatched = searched - matched
    group = {
        "group_id": task["group_id"],
        **labels,
        "queries": len(qidx),
        "searched": searched,
        "matched": matched,
        "unmatched": unmatched,
        "unsearchable": len(qidx) - searched,
        "coverage": searched / len(qidx) if qidx else np.nan,
        "novelty": unmatched / searched if searched else np.nan,
        "pair_comparisons": comparisons,
        "elapsed_seconds": time.perf_counter() - started,
        "scale": bool(_WORK_SETTINGS["scale"]),
        "tolerance": _WORK_SETTINGS["name"],
        "ltol": _WORK_SETTINGS["ltol"],
        "stol": _WORK_SETTINGS["stol"],
        "angle_tol": _WORK_SETTINGS["angle_tol"],
    }
    return {"group": group, "samples": rows}


def _build_tasks(table: pd.DataFrame, pilot: bool) -> tuple[list[dict], list[dict]]:
    uniqueness = []
    selected_groups = []
    grouped = list(table.groupby(GROUP_KEYS, sort=False, dropna=False))
    if pilot:
        systems = sorted(table.system_id.dropna().unique())
        for system in systems:
            candidates = [item for item in grouped if item[0][1] == system and len(item[1]) > 1]
            if candidates:
                selected_groups.append(max(candidates, key=lambda item: len(item[1])))
        c4_singletons = [item for item in grouped if str(item[0][0]).startswith("C4") and len(item[1]) == 1]
        if c4_singletons:
            selected_groups.append(c4_singletons[0])
    else:
        selected_groups = grouped
    for labels, frame in selected_groups:
        values = tuple(labels if isinstance(labels, tuple) else (labels,))
        uniqueness.append({
            "group_id": _group_id("uniqueness", values),
            "labels": values,
            "indices": list(frame.index),
        })

    reference = table[table.campaign == REFERENCE_CAMPAIGN]
    reference_groups = {
        key: list(group.index)
        for key, group in reference.groupby(["chem_key", "reduced_formula", "num_atoms"], sort=False, dropna=False)
    }
    query = table[table.campaign != REFERENCE_CAMPAIGN]
    novelty_groups = list(query.groupby(NOVELTY_KEYS, sort=False, dropna=False))
    if pilot:
        selected = []
        for campaign in list(dict.fromkeys(query.campaign)):
            candidates = [item for item in novelty_groups if item[0][0] == campaign]
            searchable = []
            for labels, frame in candidates:
                values = tuple(labels if isinstance(labels, tuple) else (labels,))
                _, _, _, chem_key, formula, atom_count = values
                if reference_groups.get((chem_key, formula, atom_count)):
                    searchable.append((labels, frame))
            selected.append(searchable[0] if searchable else candidates[0])
        novelty_groups = selected
    novelty = []
    for labels, frame in novelty_groups:
        values = tuple(labels if isinstance(labels, tuple) else (labels,))
        campaign, _sid, _target, chem_key, formula, atom_count = values
        reference_indices = reference_groups.get((chem_key, formula, atom_count), [])
        novelty.append({
            "group_id": _group_id("novelty", values),
            "labels": values,
            "query_indices": list(frame.index),
            "reference_indices": reference_indices,
        })
    return uniqueness, novelty


def _run_tasks(tasks: list[dict], worker, shard_dir: Path, workers: int, table: pd.DataFrame, settings: dict, resume: bool) -> list[dict]:
    shard_dir.mkdir(parents=True, exist_ok=True)
    pending = []
    results = []
    for task in tasks:
        path = shard_dir / f"{task['group_id']}.csv"
        samples_path = shard_dir / f"{task['group_id']}.samples.csv"
        if resume and path.exists() and samples_path.exists():
            shard = pd.read_csv(path)
            if len(shard):
                results.append(shard.iloc[0].to_dict())
                continue
        pending.append(task)
    failures: list[dict] = []
    if pending:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(table, settings)) as pool:
            futures = {pool.submit(worker, task): task for task in pending}
            for future in as_completed(futures):
                task = futures[future]
                try:
                    result = future.result()
                    group = pd.DataFrame([result["group"]])
                    samples = pd.DataFrame(result["samples"])
                    _atomic_write(group, shard_dir / f"{task['group_id']}.csv")
                    _atomic_write(samples, shard_dir / f"{task['group_id']}.samples.csv")
                    results.append(result["group"])
                except Exception as exc:  # noqa: BLE001
                    failures.append({"group_id": task["group_id"], "error": repr(exc)})
    if failures:
        raise RuntimeError(json.dumps(failures, indent=2))
    return results


def _collect_samples(path: Path) -> pd.DataFrame:
    frames = [pd.read_csv(file) for file in sorted(path.glob("*.samples.csv"))]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _write_status(output: Path, payload: dict) -> None:
    _atomic_json(payload, output / "status.json")


def _baseline_csv(name: str, commit: str) -> pd.DataFrame:
    path = f"experiments/E5_generative_quality/metrics/{name}"
    data = subprocess.check_output(["git", "show", f"{commit}:{path}"])
    from io import StringIO
    return pd.read_csv(StringIO(data.decode()))


def _baseline_reproduction(matching: pd.DataFrame, novelty: pd.DataFrame, config: dict, scale: bool, tolerance: str) -> pd.DataFrame:
    if scale is not True:
        return pd.DataFrame()
    commit = config["baseline_commit"]
    rows = []
    baseline_unique = _baseline_csv("uniqueness_exhaustive.csv", commit)
    current_unique = matching.rename(columns={"reduced_formula": "formula"})
    actual = current_unique.merge(
        baseline_unique[baseline_unique.tolerance == tolerance],
        on=["campaign", "system_id", "formula", "num_atoms", "tolerance"],
        suffixes=("_new", "_base"),
        how="outer",
        indicator=True,
    )
    if tolerance == "default":
        for _, row in actual.iterrows():
            rows.append({
                "metric": "uniqueness_group", "tolerance": tolerance,
                "key": json.dumps([row["campaign"], row["system_id"], row["formula"], int(row["num_atoms"])], default=str),
                "original": row.get("distinct_base"), "new": row.get("distinct_new"),
                "passed": row.get("_merge") == "both" and row.get("valid_new") == row.get("valid_base") and row.get("distinct_new") == row.get("distinct_base"),
            })
    baseline_novelty = _baseline_csv("novelty_exhaustive.csv", commit)
    current_novelty = novelty.rename(columns={
        "force_target": "target", "reduced_formula": "formula",
        "searched": "n_searched", "matched": "n_matched_reference",
    })
    novel = current_novelty.merge(
        baseline_novelty[baseline_novelty.tolerance == tolerance],
        on=["campaign", "system_id", "target", "formula", "num_atoms", "tolerance"],
        suffixes=("_new", "_base"),
        how="outer",
        indicator=True,
    )
    for _, row in novel.iterrows():
        rows.append({
            "metric": "novelty_group", "tolerance": tolerance,
            "key": json.dumps([row["campaign"], row["system_id"], row["target"], row["formula"], int(row["num_atoms"])], default=str),
            "original": row.get("n_matched_reference_base"), "new": row.get("n_matched_reference_new"),
            "passed": row.get("_merge") == "both" and row.get("n_searched_new") == row.get("n_searched_base") and row.get("n_matched_reference_new") == row.get("n_matched_reference_base"),
        })
    return pd.DataFrame(rows)


def _validate_outputs(matching: pd.DataFrame, novelty: pd.DataFrame, samples: pd.DataFrame, novelty_samples: pd.DataFrame) -> None:
    if not (matching.valid == matching.distinct + matching.duplicates).all():
        raise RuntimeError("valid != distinct + duplicates")
    if samples.sample_id.duplicated().any():
        raise RuntimeError("uniqueness sample output is not one-to-one")
    if (novelty.queries != novelty.searched + novelty.unsearchable).any():
        raise RuntimeError("queries != searched + unsearchable")
    if (novelty.searched != novelty.matched + novelty.unmatched).any():
        raise RuntimeError("searched != matched + unmatched")
    if novelty_samples.sample_id.duplicated().any():
        raise RuntimeError("novelty sample output is not one-to-one")
    statuses = novelty_samples.groupby("group_id").size().sum()
    if int(statuses) != len(novelty_samples):
        raise RuntimeError("novelty sample rows do not reconcile")


def _order_diagnostic(tasks: list[dict], matching: pd.DataFrame, output: Path, workers: int, table: pd.DataFrame, settings: dict) -> None:
    selected = [task for task in tasks if len(task["indices"]) >= 3][:8]
    permutation_tasks = []
    for task in selected:
        for seed in range(3):
            indices = list(task["indices"])
            np.random.default_rng(20270101 + seed).shuffle(indices)
            permutation_tasks.append({
                **task,
                "group_id": _group_id("order", (task["group_id"], seed)),
                "indices": indices,
                "permutation": seed,
                "base_group_id": task["group_id"],
            })
    if not permutation_tasks:
        return
    permuted = pd.DataFrame(_run_tasks(
        permutation_tasks, _uniqueness_worker, output / "order_shards", workers, table, settings, False
    ))
    base = matching[["group_id", "distinct"]].rename(columns={"group_id": "base_group_id", "distinct": "baseline_distinct"})
    joined = permuted.merge(base, on="base_group_id", how="left")
    joined["delta_distinct"] = joined["distinct"] - joined["baseline_distinct"]
    spread = joined.groupby("base_group_id").agg(
        baseline_distinct=("baseline_distinct", "first"), min_distinct=("distinct", "min"),
        max_distinct=("distinct", "max"), distinct_spread=("distinct", lambda x: x.max() - x.min()),
        max_abs_delta=("delta_distinct", lambda x: x.abs().max()),
    ).reset_index()
    _atomic_write(joined, output / "order_permutations.csv")
    _atomic_write(spread, output / "order_permutation_summary.csv")


def _summaries(matching: pd.DataFrame, novelty: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    config = _load_config()
    requested = config["expected"]["campaign_valid"].copy()
    for campaign_name, ids in config["expected"]["known_invalid"].items():
        requested[campaign_name] += len(ids)
    matching_columns = [
        "valid", "distinct", "duplicates", "singleton_group", "elapsed_seconds", "pair_comparisons"
    ]
    novelty_agg = {
        "queries": ("queries", "sum"), "searched": ("searched", "sum"), "matched": ("matched", "sum"),
        "unmatched": ("unmatched", "sum"), "unsearchable": ("unsearchable", "sum"),
        "novelty_pair_comparisons": ("pair_comparisons", "sum"),
        "novelty_runtime_seconds": ("elapsed_seconds", "sum"),
    }
    campaign_matching = matching.groupby(["campaign", "force_target", "scale", "tolerance"], dropna=False).agg(
        valid=("valid", "sum"), distinct=("distinct", "sum"), duplicates=("duplicates", "sum"),
        singleton_groups=("singleton_group", "sum"), runtime_seconds=("elapsed_seconds", "sum"),
        pair_comparisons=("pair_comparisons", "sum"),
    ).reset_index()
    campaign_matching["requested"] = campaign_matching["campaign"].map(requested)
    campaign_matching["uniqueness"] = campaign_matching["distinct"] / campaign_matching["valid"]
    campaign_novelty = novelty.groupby(["campaign", "force_target", "scale", "tolerance"], dropna=False).agg(**novelty_agg).reset_index()
    campaign = campaign_matching.merge(
        campaign_novelty, on=["campaign", "force_target", "scale", "tolerance"], how="outer"
    )
    system_matching = matching.groupby(["campaign", "system_id", "force_target", "scale", "tolerance"], dropna=False).agg(
        valid=("valid", "sum"), distinct=("distinct", "sum"), duplicates=("duplicates", "sum"),
        singleton_groups=("singleton_group", "sum"), runtime_seconds=("elapsed_seconds", "sum"),
        pair_comparisons=("pair_comparisons", "sum"),
    ).reset_index()
    system_novelty = novelty.groupby(["campaign", "system_id", "force_target", "scale", "tolerance"], dropna=False).agg(**novelty_agg).reset_index()
    system = system_matching.merge(
        system_novelty, on=["campaign", "system_id", "force_target", "scale", "tolerance"], how="outer"
    )
    for frame in (campaign, system):
        frame["coverage"] = frame["searched"] / frame["queries"]
        frame["novelty"] = np.where(frame["searched"] > 0, frame["unmatched"] / frame["searched"], np.nan)
        frame["uniqueness"] = frame["distinct"] / frame["valid"]
    group_sizes = matching.groupby(["valid", "campaign", "scale", "tolerance"]).size().reset_index(name="groups")
    formula = matching.groupby(["campaign", "system_id", "reduced_formula", "num_atoms", "scale", "tolerance"]).agg(
        valid=("valid", "sum"), distinct=("distinct", "sum"), groups=("group_id", "nunique")
    ).reset_index()
    formula["uniqueness"] = formula["distinct"] / formula["valid"]
    return campaign, system, group_sizes, formula


def _pilot_estimate(matching: pd.DataFrame, novelty: pd.DataFrame) -> dict:
    return {
        "selected_uniqueness_groups": len(matching),
        "selected_novelty_groups": len(novelty),
        "uniqueness_pair_comparisons": int(matching.pair_comparisons.sum()),
        "novelty_pair_comparisons": int(novelty.pair_comparisons.sum()),
        "runtime_seconds": float(matching.elapsed_seconds.sum() + novelty.elapsed_seconds.sum()),
        "cpu_seconds": float(matching.elapsed_seconds.sum() + novelty.elapsed_seconds.sum()),
        "peak_note": "per-process RSS not collected in this pilot; use scheduler resource log for full run",
    }


def run(args: argparse.Namespace) -> None:
    config = _load_config()
    table = _load_table()
    tolerance = next((item for item in config["settings"]["tolerances"] if item["name"] == args.tolerance), None)
    if tolerance is None:
        raise ValueError(f"unknown tolerance {args.tolerance!r}")
    if args.scale not in config["settings"]["scale_values"]:
        raise ValueError("scale must be true or false")
    settings = {"scale": args.scale, **tolerance}
    inputs = _input_manifest(table)
    payload, digest = _setting_hash(config, args.scale, tolerance, inputs)
    output = args.output_root / f"scale_{str(args.scale).lower()}_{args.tolerance}_{digest}"
    if args.pilot:
        output = args.output_root / "pilots" / f"scale_{str(args.scale).lower()}_{args.tolerance}_{digest}"
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    _atomic_json(inputs, output / "inputs.json")
    _atomic_json({
        "descriptor_manifest": config["descriptor_manifest"],
        "sample_order": table.sample_id.tolist(),
        "source_files": sorted(table.source_path.unique()),
    }, output / "input_manifest.json")
    _write_status(output, {"state": "running", "scale": args.scale, "tolerance": args.tolerance, "pilot": args.pilot})

    uniqueness_tasks, novelty_tasks = _build_tasks(table, args.pilot)
    _atomic_json({
        "uniqueness": [task["group_id"] for task in uniqueness_tasks],
        "novelty": [task["group_id"] for task in novelty_tasks],
    }, output / "expected_groups.json")
    matching = pd.DataFrame(_run_tasks(
        uniqueness_tasks, _uniqueness_worker, output / "matching_shards", args.workers, table, settings, args.resume
    ))
    novelty = pd.DataFrame(_run_tasks(
        novelty_tasks, _novelty_worker, output / "novelty_shards", args.workers, table, settings, args.resume
    ))
    sample_matches = _collect_samples(output / "matching_shards")
    novelty_samples = _collect_samples(output / "novelty_shards")
    if not args.pilot:
        if len(matching) != len(uniqueness_tasks) or len(novelty) != len(novelty_tasks):
            raise RuntimeError("not all expected group shards completed")
        if sample_matches.sample_id.nunique() != len(table):
            raise RuntimeError("uniqueness sample IDs do not reconcile")
        if novelty_samples.sample_id.nunique() != len(table) - len(table[table.campaign == REFERENCE_CAMPAIGN]):
            raise RuntimeError("novelty sample IDs do not reconcile")
    _atomic_write(matching, output / "matching_groups.csv")
    _atomic_write(sample_matches, output / "sample_matches.csv")
    _atomic_write(novelty, output / "novelty_groups.csv")
    _atomic_write(novelty_samples, output / "novelty_sample_matches.csv")
    _validate_outputs(matching, novelty, sample_matches, novelty_samples)

    campaign, system, group_sizes, formula = _summaries(matching, novelty)
    _atomic_write(campaign, output / "campaign_summary.csv")
    _atomic_write(system, output / "chemical_system_summary.csv")
    _atomic_write(group_sizes, output / "group_size_strata.csv")
    _atomic_write(formula, output / "formula_atom_count_diagnostics.csv")
    if args.pilot:
        _order_diagnostic(uniqueness_tasks, matching, output, args.workers, table, settings)
        _atomic_json(_pilot_estimate(matching, novelty), output / "pilot_estimate.json")
    else:
        reproduction = _baseline_reproduction(matching, novelty, config, args.scale, args.tolerance)
        _atomic_write(reproduction, output / "baseline_reproduction.csv")
        if len(reproduction) and not reproduction.passed.all():
            _write_status(output, {"state": "baseline_mismatch", "failed": len(reproduction[~reproduction.passed])})
            raise RuntimeError("baseline reproduction failed; inspect baseline_reproduction.csv")
    _write_status(output, {
        "state": "complete", "scale": args.scale, "tolerance": args.tolerance,
        "pilot": args.pilot, "matching_groups": len(matching), "novelty_groups": len(novelty),
        "elapsed_pair_comparisons": int(matching.pair_comparisons.sum() + novelty.pair_comparisons.sum()),
    })
    print(output)


def _parse_bool(value: str) -> bool:
    if value.lower() in {"true", "1", "yes"}:
        return True
    if value.lower() in {"false", "0", "no"}:
        return False
    raise argparse.ArgumentTypeError("expected true or false")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", type=_parse_bool, required=True)
    parser.add_argument("--tolerance", choices=("tight", "default", "loose"), required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output-root", type=Path, default=ROOT / "matching_sensitivity")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
