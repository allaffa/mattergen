#!/usr/bin/env python
"""Single-point MLIP evaluation of generated structures (no relaxation, geometry untouched).

One process per GCD; work units = (model, campaign, system, batch) from the E1/E2 result trees.
Output per unit: results/mlip/<model>/<campaign>/<system>/batch_XXXX.csv with
sample_id, energy (eV), energy_per_atom, force_rms (eV/A), force_max, stress (6, eV/A^3), status.
Committed atomically (tmp + rename); existing outputs are skipped (restartable).
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
import traceback
from pathlib import Path

import numpy as np

E2_ROOT = Path(__file__).resolve().parents[1]
ART = Path(os.environ.get("MATSIM_MODEL_ARTIFACTS_ROOT", "/lustre/orion/lrn110/proj-shared/models/artifacts"))


def load_models() -> dict:
    import yaml

    return yaml.safe_load(open(E2_ROOT / "configs" / "mlip_models.yaml"))["models"]


def build_calculator(spec: dict, device: str):
    if spec["backend"] == "mace":
        from mace.calculators import MACECalculator

        kw = {"head": spec["head"]} if spec.get("head") else {}
        return MACECalculator(model_paths=[str(ART / "mace" / f"{spec['model']}.model")], device=device, default_dtype=spec.get("dtype", "float64"), **kw)
    if spec["backend"] == "uma":
        from fairchem.core import FAIRChemCalculator
        from fairchem.core.units.mlip_unit import load_predict_unit

        b = ART / "uma" / spec["model"]
        refs = {k: str(b / f"{k}.yaml") for k in ("atom_refs", "form_elem_refs") if (b / f"{k}.yaml").exists()}
        import yaml

        refs = {k: yaml.safe_load(open(v)) for k, v in refs.items()}
        # "default" = nitro (NVIDIA-only kernels, fails on MI250X); "multigpu" = the same settings with nitro off.
        inference_settings = (
            spec.get("inference_settings_xpu", "default")
            if device == "xpu"
            else spec.get("inference_settings", "multigpu")
        )
        pu = load_predict_unit(str(b / "checkpoint.pt"), device=device, inference_settings=inference_settings, **refs)
        return FAIRChemCalculator(pu, task_name=spec.get("task", "omat"))
    raise ValueError(spec["backend"])


def evaluate(calc, atoms) -> dict:
    atoms = atoms.copy()
    atoms.calc = calc
    e = float(atoms.get_potential_energy())
    f = np.asarray(atoms.get_forces(), dtype=float)
    try:
        s = np.asarray(atoms.get_stress(voigt=True), dtype=float)
    except Exception:  # noqa: BLE001 - some calculators lack stress for exotic cells
        s = np.full(6, np.nan)
    fn = np.linalg.norm(f, axis=1)
    return {"energy": e, "energy_per_atom": e / len(atoms), "force_rms": float(np.sqrt((fn**2).mean())),
            "force_max": float(fn.max()), "force_mean": float(fn.mean()), "stress": s.tolist(),
            "finite": bool(np.isfinite(e) and np.isfinite(f).all())}


def units(manifest_csv: Path, models: list[str]):
    import pandas as pd

    m = pd.read_csv(manifest_csv, keep_default_na=False, na_values=[""])
    m = m[m.structure_path.notna() & (m.structure_frame >= 0)]
    for mod in models:
        for (camp, sid, sp), g in m.groupby(["campaign", "system_id", "structure_path"]):
            yield mod, camp, sid, sp, g[["sample_id", "structure_frame", "requested_system", "chemical_outcome"]].to_dict("records")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", action="append", required=True, help="sample manifest CSV(s) (paths relative to --root of each)")
    ap.add_argument("--root", action="append", required=True, help="directory the manifest structure paths are relative to")
    ap.add_argument("--models", required=True, help="comma-separated model ids from configs/mlip_models.yaml")
    ap.add_argument("--out", default=str(E2_ROOT / "results" / "mlip"))
    ap.add_argument("--worker-index", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-units", type=int, default=0)
    ap.add_argument("--min-volume-per-atom", type=float, default=0.0,
                    help="record structures below this volume (A^3/atom) as errors; collapsed cells can stall the neighbour search")
    args = ap.parse_args()

    import ase.io
    import pandas as pd

    specs = load_models()
    models = args.models.split(",")
    work = []
    for man, root in zip(args.manifest, args.root):
        work += [(u, Path(root)) for u in units(Path(man), models)]
    work = work[args.worker_index :: args.num_workers]
    out = Path(args.out)
    calc, cur = None, None
    n_done = 0
    print(f"[{socket.gethostname()}] worker {args.worker_index}/{args.num_workers}: {len(work)} units", flush=True)
    for (mod, camp, sid, sp, rows), root in work:
        dst = out / mod / camp / sid / (Path(sp).parent.name + ".csv")
        if dst.exists():
            continue
        if cur != mod:
            t0 = time.time()
            calc, cur = build_calculator(specs[mod], args.device), mod
            print(f"loaded {mod} in {time.time()-t0:.1f}s", flush=True)
        frames = ase.io.read(root / sp, index=":", format="extxyz")
        recs = []
        t0 = time.time()
        for r in rows:
            rec = {"sample_id": r["sample_id"], "model": mod, "campaign": camp, "system_id": sid,
                   "requested_system": r["requested_system"], "chemical_outcome": r["chemical_outcome"]}
            at = frames[int(r["structure_frame"])]
            assert at.info.get("sample_id") == r["sample_id"], (sp, r["sample_id"])
            rec["num_atoms"] = len(at)
            try:
                if at.get_volume() / len(at) < args.min_volume_per_atom:
                    raise ValueError(f"collapsed cell: {at.get_volume() / len(at):.3g} A^3/atom")
                # Z = 101 is the unresolved mask token; as an out-of-range index it aborts UMA on XPU, which try/except cannot catch.
                if at.numbers.max() > 100:
                    raise ValueError(f"atomic number {at.numbers.max()} is not a readable element")
                rec |= evaluate(calc, at) | {"status": "ok", "error": ""}
            except Exception as e:  # noqa: BLE001 - unsupported elements etc. are recorded, not fatal
                rec |= {"status": "error", "error": f"{type(e).__name__}: {e}"[:300]}
            recs.append(rec)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(f".tmp{os.getpid()}")
        pd.DataFrame(recs).to_csv(tmp, index=False)
        os.replace(tmp, dst)
        n_ok = sum(r["status"] == "ok" for r in recs)
        print(f"{mod} {camp} {sid} {dst.stem}: {n_ok}/{len(recs)} ok ({time.time()-t0:.1f}s)", flush=True)
        n_done += 1
        if args.max_units and n_done >= args.max_units:
            break
    json.dump({"worker": args.worker_index, "units_done": n_done, "host": socket.gethostname(), "job": os.environ.get("SLURM_JOB_ID", "")},
              open(out / f"_worker_{os.environ.get('SLURM_JOB_ID', 'local')}_{args.worker_index}.json", "w") if out.exists() else sys.stdout)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
