"""Generation worker for E1: one independent process per accelerator device.

Work unit = (campaign, chemical system, plan batch). The worker claims units atomically, generates
each batch with the repository's guided predictor-corrector sampler, stores the original
geometries (extxyz + lossless npz) and a per-sample manifest, and commits the batch atomically.
Re-running the worker skips committed batches (restart) and never overwrites them (duplicate safety).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import socket
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e1lib import store  # noqa: E402
from e1lib.chem import PLAN_ID, SYSTEMS, WORK_ROOT, system_string  # noqa: E402
from e1lib.plan import (  # noqa: E402
    batches_of,
    load_config,
    sample_id,
    system_dirname,
)

E1_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = E1_ROOT.parents[1]


# ----------------------------------------------------------------------------- helpers
def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def read_plan(plan_csv: Path) -> dict[str, list[dict]]:
    import csv

    per_sys: dict[str, list[dict]] = {}
    with open(plan_csv) as f:
        for r in csv.DictReader(f):
            for k in ("index", "num_atoms", "seed", "batch_index", "index_in_batch", "batch_seed"):
                r[k] = int(r[k])
            per_sys.setdefault(r["system_id"], []).append(r)
    return per_sys


def checkpoint_identity(model_cfg: dict, cache_dir: Path) -> dict:
    """Resolved checkpoint path + sha256 (cached next to the results so large files are hashed once)."""
    from mattergen.common.utils.data_classes import MatterGenCheckpointInfo

    info = MatterGenCheckpointInfo(model_path=(REPO_ROOT / model_cfg["model_path"]).resolve(), load_epoch=model_cfg["load_epoch"])
    ckpt = Path(info.checkpoint_path).resolve()
    cache = cache_dir / f"checkpoint_{ckpt.parent.parent.name}.json"
    st = ckpt.stat()
    if cache.is_file():
        c = json.load(open(cache))
        if c.get("size") == st.st_size and c.get("mtime") == st.st_mtime:
            return c
    rec = {
        "checkpoint_path": str(ckpt), "size": st.st_size, "mtime": st.st_mtime, "sha256": sha256_file(ckpt),
        "config_path": str((REPO_ROOT / model_cfg["model_path"]).resolve() / "config.yaml"),
        "config_sha256": sha256_file(REPO_ROOT / model_cfg["model_path"] / "config.yaml"),
        "source": model_cfg.get("source", ""),
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(f".tmp{os.getpid()}")
    json.dump(rec, open(tmp, "w"), indent=1)
    os.replace(tmp, cache)
    return rec


def _accel(torch):
    """Return the active accelerator module (torch.cuda for CUDA/ROCm, torch.xpu for Intel), or None."""
    if torch.cuda.is_available():
        return torch.cuda
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.xpu
    return None


def env_info() -> dict:
    import torch

    d = {
        "hostname": socket.gethostname(), "python": platform.python_version(), "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None), "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "pbs_job_id": os.environ.get("PBS_JOBID", ""), "pals_rankid": os.environ.get("PALS_RANKID", ""),
        "slurm_procid": os.environ.get("SLURM_PROCID", ""), "slurm_nodelist": os.environ.get("SLURM_JOB_NODELIST", ""),
        "facility": ("OLCF Frontier" if "frontier" in socket.gethostname()
                     else "ALCF Aurora" if "aurora" in socket.getfqdn() + os.environ.get("PBS_JOBID", "")
                     else socket.gethostname()),
    }
    acc = _accel(torch)
    if acc is not None:
        d["gpu"] = acc.get_device_name(0)
        d["gpu_count_visible"] = acc.device_count()
    return d


class Heartbeat(threading.Thread):
    def __init__(self, path: Path, token: str, period: float = 60.0):
        super().__init__(daemon=True)
        self.path, self.token, self.period, self._stop_evt = path, token, period, threading.Event()

    def run(self):
        while not self._stop_evt.wait(self.period):
            if not store.heartbeat(self.path, self.token):
                print(f"WARNING: lost claim {self.path}", flush=True)
                return

    def stop(self):
        self._stop_evt.set()


# ----------------------------------------------------------------------------- model / sampler
class CampaignRuntime:
    """Loads the model of one campaign once and builds the guided sampler through CrystalGenerator."""

    def __init__(self, cfg: dict, campaign: str, results_root: Path, batch_size: int, n_steps: int | None = None):
        import torch
        from hydra.utils import instantiate
        from omegaconf import OmegaConf

        from mattergen.common.utils.data_classes import MatterGenCheckpointInfo
        from mattergen.generator import CrystalGenerator

        self.cfg, self.campaign = cfg, campaign
        c = cfg["campaigns"][campaign]
        self.camp_cfg = c
        self.model_key = c["model"]
        mcfg = cfg["models"][self.model_key]
        self.ckpt = checkpoint_identity(mcfg, results_root / "_provenance")

        overrides = []
        if c["element_mask"]:
            overrides.append(
                "++model_module.diffusion_module.model.element_mask_func={_target_:'mattergen.denoiser.mask_disallowed_elements',_partial_:True}"
            )
        if n_steps:  # debug only: D3PM schedule length must match the sampler's N
            overrides.append(f"model_module.diffusion_module.corruption.discrete_corruptions.atomic_numbers.d3pm.schedule.num_steps={n_steps}")
        info = MatterGenCheckpointInfo(
            model_path=(REPO_ROOT / mcfg["model_path"]).resolve(),
            load_epoch=mcfg["load_epoch"],
            config_overrides=overrides,
            strict_checkpoint_loading=True,
        )
        s = cfg["sampling"]
        sampling_overrides = [f"sampler_partial.N={n_steps or s['N']}", f"sampler_partial.n_steps_corrector={s['n_steps_corrector']}"]
        self.generator = CrystalGenerator(
            checkpoint_info=info,
            properties_to_condition_on={"chemical_system": "placeholder"},
            batch_size=batch_size,
            num_batches=1,
            diffusion_guidance_factor=float(c.get("guidance_scale", s["guidance_scale"])),  # a campaign may override it
            sampling_config_path=(REPO_ROOT / s["sampling_config_dir"]).resolve(),
            sampling_config_name=s["sampling_config_name"],
            sampling_config_overrides=sampling_overrides,
            record_trajectories=False,
        )
        self.model = self.generator.model  # loads checkpoint (strict) onto the visible accelerator
        self.model.eval()
        self.sampling_config = self.generator.load_sampling_config(batch_size=batch_size, num_batches=1)
        self.sampling_yaml = OmegaConf.to_yaml(self.sampling_config, resolve=True)
        self.sampling_config_id = hashlib.sha256(self.sampling_yaml.encode()).hexdigest()[:12]
        sampler_partial = instantiate(self.sampling_config.sampler_partial)
        self.sampler = sampler_partial(pl_module=self.model, distributed=False)
        self.torch = torch
        self.model_cfg_yaml = OmegaConf.to_yaml(info.config, resolve=True)
        self.trained_fields = list(self.model.diffusion_module.model.cond_fields_model_was_trained_on)
        for f in c["properties"] + c["disabled_fields"]:
            assert f in self.trained_fields, f"{f} not supported by {self.model_key}: {self.trained_fields}"
        for f in c.get("property_values", {}):
            assert f in c["properties"] and f != "chemical_system", f"property_values[{f}] must be an active numeric field"

    # ---- conditioning data -------------------------------------------------------------------
    def conditioning_batch(self, sid: str, num_atoms: list[int]):
        from mattergen.common.data.collate import collate
        from mattergen.common.data.dataset import NumAtomsCrystalDataset
        from mattergen.common.data.transform import SetProperty

        tf = []
        if "chemical_system" not in self.camp_cfg.get("disabled_fields", []):
            label = system_string(SYSTEMS[sid]["elements"])
            tf.append(SetProperty("chemical_system", label))
        tf += [SetProperty(k, float(v)) for k, v in self.camp_cfg.get("property_values", {}).items()]
        ds = NumAtomsCrystalDataset(num_atoms=np.asarray(num_atoms), transforms=tf)
        return collate([ds[i] for i in range(len(ds))])

    def audit_conditioning(self, cond_batch) -> dict:
        """Prove which conditions reach the denoiser; raises if force conditioning is not disabled."""
        from mattergen.property_embeddings import get_use_unconditional_embedding

        torch = self.torch
        kept = self.sampler._keep_conditioning_fn(cond_batch.clone())
        removed = self.sampler._remove_conditioning_fn(cond_batch.clone())
        audit = {"campaign": self.campaign, "trained_fields": self.trained_fields, "fields": {}}
        pes = getattr(self.model.diffusion_module.model, "property_embeddings", {})
        for f in self.trained_fields:
            uncond_in_cond_pass = bool(get_use_unconditional_embedding(kept, f).all())
            uncond_in_guid_pass = bool(get_use_unconditional_embedding(removed, f).all())
            rec = {
                "field_present_in_conditioning_batch": f in cond_batch.keys(),
                "unconditional_embedding_in_conditional_pass": uncond_in_cond_pass,
                "unconditional_embedding_in_unconditional_pass": uncond_in_guid_pass,
            }
            if f in pes:
                with torch.no_grad():
                    emb = pes[f](kept.to(self.sampler._device))
                    ref = pes[f].unconditional_embedding_module(x=kept["num_atoms"]).to(emb.device)
                    rec["conditional_pass_embedding_equals_unconditional_embedding"] = bool(torch.equal(emb, ref))
            audit["fields"][f] = rec
            want_disabled = f in self.camp_cfg["disabled_fields"]
            want_active = f in self.camp_cfg["properties"]
            if want_disabled and not uncond_in_cond_pass:
                raise RuntimeError(f"Conditioning field {f} must be disabled but the conditional pass uses its conditional embedding")
            if want_active and uncond_in_cond_pass:
                raise RuntimeError(f"Conditioning field {f} must be active but the conditional pass uses the unconditional embedding")
            if want_active and rec.get("conditional_pass_embedding_equals_unconditional_embedding"):
                raise RuntimeError(f"Conditioning field {f} produced the unconditional embedding although it should be active")
        audit["ok"] = True
        return audit

    # ---- one batch ---------------------------------------------------------------------------
    def sample_batch(self, sid: str, plan_rows: list[dict], seed: int):
        torch = self.torch
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        acc = _accel(torch)
        if acc is not None:
            acc.manual_seed_all(seed)
            acc.reset_peak_memory_stats()
        cond = self.conditioning_batch(sid, [r["num_atoms"] for r in plan_rows]).to(self.sampler._device)
        t0 = time.time()
        _, mean = self.sampler.sample(cond, None)  # `mean` = final denoised configuration, as in mattergen-generate
        wall = time.time() - t0
        mean = mean.to("cpu")
        n_atoms = mean["num_atoms"].reshape(-1).tolist()
        z = mean["atomic_numbers"].reshape(-1).numpy()
        frac = mean["pos"].reshape(-1, 3).numpy()
        cell = mean["cell"].reshape(-1, 3, 3).numpy()
        peak = acc.max_memory_allocated() / 2**30 if acc is not None else 0.0
        return n_atoms, z, frac, cell, {"sampling_wall_s": wall, "peak_gpu_mem_gib": peak}


def write_batch(rt: CampaignRuntime, sid: str, plan_rows: list[dict], res, attempts: int, results_root: Path, final_dir: Path):
    """Serialize one generated batch (original geometries untouched) and commit it atomically."""
    import ase.io
    from pymatgen.io.ase import AseAtomsAdaptor

    from mattergen.common.utils.data_utils import lattice_matrix_to_params_torch
    from mattergen.common.utils.eval_utils import make_structure

    torch = rt.torch
    n_atoms, z, frac, cell, timing = res
    c = rt.camp_cfg
    chemical_requested = "chemical_system" not in c.get("disabled_fields", [])
    label = system_string(SYSTEMS[sid]["elements"]) if chemical_requested else None
    tmp = final_dir.with_name(final_dir.name + f".tmp-{os.getpid()}-{int(time.time())}")
    tmp.mkdir(parents=True)
    offsets = np.concatenate([[0], np.cumsum(n_atoms)])
    lengths, angles = lattice_matrix_to_params_torch(torch.as_tensor(cell))
    lengths, angles = lengths.numpy(), angles.numpy()

    ids = [sample_id(rt.cfg["plan_id"], rt.campaign, sid, r["index"]) for r in plan_rows]
    atoms_list, frame_of = [], {}
    ser_err: dict[int, str] = {}
    for i, r in enumerate(plan_rows):
        zi, fi = z[offsets[i] : offsets[i + 1]], frac[offsets[i] : offsets[i + 1]]
        try:
            st = make_structure(lengths=lengths[i], angles=angles[i], atom_types=zi.astype(int), frac_coords=fi)
            at = AseAtomsAdaptor.get_atoms(st)
            at.info.update({"sample_id": ids[i], "campaign": rt.campaign, "requested_system": label or "", "seed": int(r["seed"]), "batch_seed": int(r["batch_seed"])})
            frame_of[i] = len(atoms_list)
            atoms_list.append(at)
        except Exception as e:  # noqa: BLE001 - invalid configurations are legitimate outcomes
            ser_err[i] = f"{type(e).__name__}: {e}"[:200]
    ase.io.write(tmp / "structures.extxyz", atoms_list, format="extxyz")
    np.savez_compressed(
        tmp / "raw.npz", sample_ids=np.array(ids), num_atoms=np.asarray(n_atoms), atomic_numbers=z,
        frac_coords=frac, cell=cell, lengths=lengths, angles=angles,
    )

    rel = final_dir.relative_to(results_root.parent) if results_root.parent in final_dir.parents else final_dir
    rows = []
    env = env_info()
    for i, r in enumerate(plan_rows):
        ev = store.evaluate_arrays(label, frac[offsets[i] : offsets[i + 1]], cell[i], z[offsets[i] : offsets[i + 1]], int(n_atoms[i]))
        row = {
            "sample_id": ids[i], "campaign": rt.campaign, "system_id": sid, "requested_system": label or "",
            "model_id": rt.model_key, "checkpoint_path": rt.ckpt["checkpoint_path"], "checkpoint_sha256": rt.ckpt["sha256"],
            "num_atoms_requested": r["num_atoms"], "num_atoms": int(n_atoms[i]), "seed": r["seed"],
            "batch_index": r["batch_index"], "batch_seed": r["batch_seed"], "index_in_batch": r["index_in_batch"],
            "batch_size": len(plan_rows), "sampling_config_id": rt.sampling_config_id,
            "generation_status": "success", "failure_reason": f"extxyz_serialization_failed: {ser_err[i]}" if i in ser_err else "",
            "structure_path": str(rel / "structures.extxyz") if i in frame_of else "",
            "structure_frame": frame_of.get(i, -1), "raw_path": str(rel / "raw.npz"), "raw_index": i,
            "attempts": attempts, "job_id": env["slurm_job_id"], "hostname": env["hostname"],
            **ev,
        }
        rows.append(row)
    with open(tmp / "manifest.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps({k: row.get(k) for k in store.MANIFEST_COLUMNS}) + "\n")
    meta = {"campaign": rt.campaign, "system_id": sid, "batch_index": plan_rows[0]["batch_index"], "batch_size": len(plan_rows),
            "batch_seed": plan_rows[0]["batch_seed"], "attempts": attempts, "env": env, **timing,
            "sampling_config_id": rt.sampling_config_id, "element_mask": c["element_mask"],
            "disabled_fields": c["disabled_fields"], "properties": c["properties"], "property_values": c.get("property_values", {}),
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
    json.dump(meta, open(tmp / "batch_meta.json", "w"), indent=1)
    store.commit_batch(tmp, final_dir)
    return rows, meta


def write_failed_batch(rt: CampaignRuntime, sid: str, plan_rows: list[dict], reason: str, attempts: int, results_root: Path, final_dir: Path):
    chemical_requested = "chemical_system" not in getattr(rt, "camp_cfg", {}).get("disabled_fields", [])
    label = system_string(SYSTEMS[sid]["elements"]) if chemical_requested else ""
    tmp = final_dir.with_name(final_dir.name + f".tmp-{os.getpid()}-{int(time.time())}")
    tmp.mkdir(parents=True)
    env = env_info()
    with open(tmp / "manifest.jsonl", "w") as f:
        for r in plan_rows:
            row = {
                "sample_id": sample_id(rt.cfg["plan_id"], rt.campaign, sid, r["index"]), "campaign": rt.campaign, "system_id": sid,
                "requested_system": label, "model_id": rt.model_key, "checkpoint_path": rt.ckpt["checkpoint_path"],
                "checkpoint_sha256": rt.ckpt["sha256"], "num_atoms_requested": r["num_atoms"], "seed": r["seed"],
                "batch_index": r["batch_index"], "batch_seed": r["batch_seed"], "index_in_batch": r["index_in_batch"],
                "batch_size": len(plan_rows), "sampling_config_id": rt.sampling_config_id, "attempts": attempts,
                "job_id": env["slurm_job_id"], "hostname": env["hostname"], **store.failed_row_fields(reason),
            }
            f.write(json.dumps({k: row.get(k) for k in store.MANIFEST_COLUMNS}) + "\n")
    json.dump({"campaign": rt.campaign, "system_id": sid, "status": "failed", "reason": reason, "attempts": attempts, "env": env}, open(tmp / "batch_meta.json", "w"), indent=1)
    store.commit_batch(tmp, final_dir)


def write_campaign_provenance(rt: CampaignRuntime, results_root: Path, audit: dict | None):
    d = results_root / rt.campaign / "_provenance"
    d.mkdir(parents=True, exist_ok=True)
    for name, text in (("resolved_sampling_config.yaml", rt.sampling_yaml), ("resolved_model_config.yaml", rt.model_cfg_yaml)):
        p = d / name
        if not p.exists():
            p.write_text(text)
    p = d / "campaign.json"
    if not p.exists():
        json.dump({"campaign": rt.campaign, "campaign_config": rt.camp_cfg, "checkpoint": rt.ckpt, "sampling_config_id": rt.sampling_config_id,
                   "sampling": rt.cfg["sampling"], "plan_id": rt.cfg["plan_id"], "base_seed": rt.cfg["base_seed"], "batch_size": rt.cfg["batch_size"]}, open(p, "w"), indent=1)
    if audit is not None:
        pa = d / "conditioning_audit.json"
        if not pa.exists():
            json.dump(audit, open(pa, "w"), indent=1)


# ----------------------------------------------------------------------------- main loop
def run_unit(rt: CampaignRuntime, cfg: dict, sid: str, b: int, plan_rows: list[dict], results_root: Path, audit_done: set, retry_failed: bool, stale_seconds: float = 1800.0):
    final_dir = store.batch_path(results_root, rt.campaign, sid, b)
    log = store.system_root(results_root, rt.campaign, sid) / "attempts.jsonl"

    def failed_batch() -> bool:
        return store.is_complete(final_dir) and any(r["generation_status"] == "failed" for r in store.read_batch_manifest(final_dir))

    if final_dir.exists() and not (retry_failed and failed_batch()):
        return "skipped_complete"
    cl = store.claim_path(results_root, rt.campaign, sid, b)
    token = store.try_claim(cl, stale_seconds=stale_seconds, owner={"unit": f"{rt.campaign}/{sid}/{b}"})
    if token is None:
        return "skipped_claimed"
    hb = Heartbeat(cl, token)
    hb.start()
    try:
        if final_dir.exists():  # recheck under the claim: another worker may have committed or retired it
            if not (retry_failed and failed_batch()):
                return "skipped_complete"
            retired = store.system_root(results_root, rt.campaign, sid) / "retired"
            retired.mkdir(exist_ok=True)
            os.rename(final_dir, retired / f"{final_dir.name}.{int(time.time())}")
        seed = plan_rows[0]["batch_seed"]
        last_err = ""
        for attempt in range(1, int(cfg["max_attempts_per_batch"]) + 1):
            t0 = time.time()
            try:
                if rt.campaign not in audit_done:
                    audit = rt.audit_conditioning(rt.conditioning_batch(sid, [r["num_atoms"] for r in plan_rows]))
                    write_campaign_provenance(rt, results_root, audit)
                    audit_done.add(rt.campaign)
                res = rt.sample_batch(sid, plan_rows, seed)
                rows, meta = write_batch(rt, sid, plan_rows, res, attempt, results_root, final_dir)
                store.append_jsonl(log, {"campaign": rt.campaign, "system_id": sid, "batch_index": b, "attempt": attempt, "seed": seed, "status": "success",
                                         "wall_s": time.time() - t0, "job_id": os.environ.get("SLURM_JOB_ID") or os.environ.get("PBS_JOBID", ""), "host": socket.gethostname(), **meta})
                return "generated"
            except Exception as e:  # noqa: BLE001
                last_err = f"{type(e).__name__}: {e}"[:500]
                store.append_jsonl(log, {"campaign": rt.campaign, "system_id": sid, "batch_index": b, "attempt": attempt, "seed": seed, "status": "error",
                                         "error": last_err, "traceback": traceback.format_exc()[-3000:], "wall_s": time.time() - t0,
                                         "job_id": os.environ.get("SLURM_JOB_ID") or os.environ.get("PBS_JOBID", ""), "host": socket.gethostname()})
                if "conditioning field" in last_err.lower():
                    raise  # protocol violation, not a retryable software failure
                acc = _accel(rt.torch)
                if acc is not None:
                    acc.empty_cache()
        write_failed_batch(rt, sid, plan_rows, last_err, int(cfg["max_attempts_per_batch"]), results_root, final_dir)
        return "failed"
    finally:
        hb.stop()
        store.release_claim(cl, token)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan-config", default=str(WORK_ROOT / "configs" / f"plan_config_{PLAN_ID}.json"))
    ap.add_argument("--plan-csv", default=str(WORK_ROOT / "configs" / f"sample_plan_{PLAN_ID}.csv"))
    ap.add_argument("--results-root", default=str(WORK_ROOT / "results"))
    ap.add_argument("--campaigns", default="C1_mattergen,C2_chemforcegen")
    ap.add_argument("--systems", default=",".join(SYSTEMS))
    ap.add_argument("--worker-index", type=int, default=0, help="rotates the unit order so workers start on different units")
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--max-units", type=int, default=0)
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--stale-seconds", type=float, default=1800.0)
    ap.add_argument("--n-steps", type=int, default=None, help="debug only: override the number of reverse-diffusion steps")
    args = ap.parse_args()

    cfg = json.load(open(args.plan_config))
    results_root = Path(args.results_root)
    plan = read_plan(Path(args.plan_csv))
    campaigns = args.campaigns.split(",")
    systems = args.systems.split(",")
    units = [(c, sid, b) for c in campaigns for sid in systems for b in sorted(batches_of(plan[sid]))]
    k = (args.worker_index * len(units)) // max(args.num_workers, 1)
    units = units[k:] + units[:k]

    runtimes: dict[str, CampaignRuntime] = {}
    audit_done: set = set()
    counts: dict[str, int] = {}
    done_units = 0
    print(f"[{socket.gethostname()}] worker {args.worker_index}/{args.num_workers}: {len(units)} units", flush=True)
    for c, sid, b in units:
        final_dir = store.batch_path(results_root, c, sid, b)
        if store.is_complete(final_dir) and not args.retry_failed:
            counts["skipped_complete"] = counts.get("skipped_complete", 0) + 1
            continue
        if c not in runtimes:
            t0 = time.time()
            runtimes[c] = CampaignRuntime(cfg, c, results_root, int(cfg["batch_size"]), n_steps=args.n_steps)
            print(f"loaded {c} in {time.time()-t0:.1f}s (sampling_config_id={runtimes[c].sampling_config_id})", flush=True)
        rows = batches_of(plan[sid])[b]
        t0 = time.time()
        status = run_unit(runtimes[c], cfg, sid, b, rows, results_root, audit_done, args.retry_failed, args.stale_seconds)
        counts[status] = counts.get(status, 0) + 1
        print(f"{c} {sid} batch {b}: {status} ({time.time()-t0:.1f}s)", flush=True)
        if status in ("generated", "failed"):
            done_units += 1
            if args.max_units and done_units >= args.max_units:
                break
    print("worker summary:", json.dumps(counts), flush=True)


if __name__ == "__main__":
    main()
