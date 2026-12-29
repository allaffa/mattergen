"""Persistent, restartable, duplicate-safe storage of generated batches and sample manifests."""
from __future__ import annotations

import json
import os
import socket
import time
import uuid
from pathlib import Path

import numpy as np

from .chem import (
    EXACT,
    UNEVALUABLE,
    classify,
    composition_counts,
    generated_elements,
    parse_elements,
    reduced_formula,
    system_string,
)
from .plan import system_dirname
from .structural import check_structure

MANIFEST_COLUMNS = [
    "sample_id", "campaign", "system_id", "requested_system", "model_id", "checkpoint_path", "checkpoint_sha256",
    "num_atoms_requested", "num_atoms", "seed", "batch_index", "batch_seed", "index_in_batch", "batch_size",
    "sampling_config_id", "generation_status", "failure_reason", "structural_valid", "structural_issues",
    "generated_elements", "generated_system", "composition", "reduced_formula", "chemical_outcome",
    "missing_elements", "unwanted_elements", "structure_path", "structure_frame", "raw_path", "raw_index",
    "attempts", "job_id", "hostname",
]


# ----------------------------------------------------------------------------- paths
def system_root(results_root: Path, campaign: str, sid: str) -> Path:
    return Path(results_root) / campaign / system_dirname(sid)


def batch_path(results_root: Path, campaign: str, sid: str, batch_index: int) -> Path:
    return system_root(results_root, campaign, sid) / "batches" / f"batch_{batch_index:04d}"


def is_complete(path: Path) -> bool:
    return (Path(path) / "DONE").is_file() and (Path(path) / "manifest.jsonl").is_file()


# ----------------------------------------------------------------------------- manifest rows
def evaluate_arrays(requested: str | None, frac_coords, cell, atomic_numbers, num_atoms: int) -> dict:
    """Chemical + structural evaluation of one generated configuration (geometry untouched)."""
    valid, issues = check_structure(frac_coords, cell, atomic_numbers, num_atoms)
    z = np.asarray(atomic_numbers).reshape(-1)
    z_int = np.rint(z.astype(np.float64)).astype(int) if np.all(np.isfinite(z.astype(np.float64))) else None
    gen = generated_elements(z_int.tolist()) if z_int is not None else None
    req = parse_elements(requested) if requested is not None else None
    outcome = classify(req, gen) if req is not None else UNEVALUABLE
    out = {
        "structural_valid": bool(valid),
        "structural_issues": ";".join(issues),
        "chemical_outcome": outcome if req is not None else "not_requested",
        "generated_elements": ";".join(sorted(gen)) if gen is not None else "",
        "generated_system": system_string(gen) if gen is not None else "",
        "composition": json.dumps(composition_counts(z_int.tolist())) if gen is not None else "",
        "reduced_formula": reduced_formula(composition_counts(z_int.tolist())) if gen is not None else "",
        "missing_elements": ";".join(sorted(req - gen)) if req is not None and gen is not None else "",
        "unwanted_elements": ";".join(sorted(gen - req)) if req is not None and gen is not None else "",
    }
    return out


def failed_row_fields(reason: str) -> dict:
    return {
        "structural_valid": False,
        "structural_issues": "not_available",
        "chemical_outcome": UNEVALUABLE,
        "generated_elements": "", "generated_system": "", "composition": "", "reduced_formula": "",
        "missing_elements": "", "unwanted_elements": "",
        "generation_status": "failed", "failure_reason": reason,
        "structure_path": "", "structure_frame": -1, "raw_path": "", "raw_index": -1, "num_atoms": 0,
    }


# ----------------------------------------------------------------------------- batch commit / claims
def commit_batch(tmp_dir: Path, final_dir: Path) -> None:
    """Atomically publish a fully written batch directory. Refuses to overwrite an existing batch."""
    tmp_dir, final_dir = Path(tmp_dir), Path(final_dir)
    (tmp_dir / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")
    if final_dir.exists():
        raise FileExistsError(f"Batch already exists, refusing to overwrite: {final_dir}")
    os.rename(tmp_dir, final_dir)


def append_jsonl(path: Path, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def claim_path(results_root: Path, campaign: str, sid: str, batch_index: int) -> Path:
    return system_root(results_root, campaign, sid) / "claims" / f"batch_{batch_index:04d}.claim"


def _claim_token(path: Path) -> str | None:
    try:
        return json.loads(Path(path).read_text()).get("token")
    except (FileNotFoundError, ValueError):
        return None


def _create_claim(path: Path, payload: str) -> bool:
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as f:
        f.write(payload)
    return True


def try_claim(path: Path, stale_seconds: float = 1800.0, owner: dict | None = None) -> str | None:
    """Atomically claim a work unit; returns the owner token, or None if another worker holds it.

    A claim whose heartbeat is older than stale_seconds is taken over, but only by the worker that
    also creates `<claim>.takeover` (O_EXCL), and only if the claim is still stale under that lock.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    payload = json.dumps({"host": socket.gethostname(), "pid": os.getpid(), "job_id": os.environ.get("SLURM_JOB_ID") or os.environ.get("PBS_JOBID", ""),
                          "token": token, **(owner or {})})
    if _create_claim(path, payload):
        return token
    lock = path.with_name(path.name + ".takeover")
    try:
        if time.time() - lock.stat().st_mtime > stale_seconds:  # takeover lock of a worker that died mid-takeover
            os.remove(lock)
    except FileNotFoundError:
        pass
    if not _create_claim(lock, token):
        return None
    try:
        try:
            if time.time() - path.stat().st_mtime < stale_seconds:
                return None
            os.rename(path, path.with_name(path.name + f".stale-{uuid.uuid4().hex[:8]}"))
        except FileNotFoundError:
            pass
        return token if _create_claim(path, payload) else None
    finally:
        try:
            os.remove(lock)
        except FileNotFoundError:
            pass


def heartbeat(path: Path, token: str) -> bool:
    """Refresh the claim if this worker still owns it; returns False once it has been taken over."""
    if _claim_token(path) != token:
        return False
    try:
        os.utime(path, None)
    except FileNotFoundError:
        return False
    return True


def release_claim(path: Path, token: str) -> None:
    if _claim_token(path) != token:
        return
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


# ----------------------------------------------------------------------------- reading / aggregation
def read_batch_manifest(batch_dir: Path) -> list[dict]:
    rows = []
    with open(Path(batch_dir) / "manifest.jsonl") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def collect_manifest_rows(results_root: Path, campaigns: list[str], system_ids: list[str]) -> list[dict]:
    """All rows from every completed batch of every worker, in deterministic order."""
    rows: list[dict] = []
    for c in campaigns:
        for sid in system_ids:
            bdir = system_root(results_root, c, sid) / "batches"
            if not bdir.is_dir():
                continue
            for b in sorted(p for p in bdir.iterdir() if p.is_dir() and p.name.startswith("batch_") and is_complete(p)):
                rows.extend(read_batch_manifest(b))
    return rows


def audit_manifest(rows: list[dict], expected_ids: list[str]) -> dict:
    """Detect duplicate, missing and unexpected sample identifiers."""
    seen: dict[str, int] = {}
    for r in rows:
        seen[r["sample_id"]] = seen.get(r["sample_id"], 0) + 1
    expected = set(expected_ids)
    return {
        "n_rows": len(rows),
        "n_expected": len(expected),
        "duplicates": sorted(k for k, v in seen.items() if v > 1),
        "missing": sorted(expected - set(seen)),
        "unexpected": sorted(set(seen) - expected),
    }


def unique_rows(rows: list[dict]) -> list[dict]:
    """First occurrence of each sample_id (aggregation never double-counts)."""
    out, seen = [], set()
    for r in rows:
        if r["sample_id"] not in seen:
            seen.add(r["sample_id"])
            out.append(r)
    return out
