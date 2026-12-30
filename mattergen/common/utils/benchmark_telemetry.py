from __future__ import annotations

import json
import os
import resource
import socket
import time
from pathlib import Path
from typing import Any

import torch


class RankTelemetry:
    def __init__(self) -> None:
        root = os.environ.get("MATTERGEN_BENCHMARK_DIR")
        self.enabled = bool(root)
        self.root = Path(root) if root else None
        self.started_ns = time.time_ns()
        self.rank = 0
        self.world_size = 1
        self.local_rank = 0
        self.backend = ""
        self.warmup_steps = int(os.environ.get("MATTERGEN_BENCHMARK_WARMUP_STEPS", "0"))
        self.stream = None

    def initialize(
        self,
        *,
        rank: int,
        world_size: int,
        local_rank: int,
        backend: str,
        device: torch.device,
    ) -> None:
        if not self.enabled or self.root is None:
            return
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.local_rank = int(local_rank)
        self.backend = backend
        self.root.mkdir(parents=True, exist_ok=True)
        self.stream = (self.root / f"rank-{rank:06d}.jsonl").open("a", buffering=1)
        visible = {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "rocr_visible_devices": os.environ.get("ROCR_VISIBLE_DEVICES", ""),
            "ze_affinity_mask": os.environ.get("ZE_AFFINITY_MASK", ""),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
            "pbs_job_id": os.environ.get("PBS_JOBID", ""),
        }
        try:
            cpu_affinity = sorted(os.sched_getaffinity(0))
        except AttributeError:
            cpu_affinity = []
        self.write(
            {
                "event": "rank_initialized",
                "hostname": socket.gethostname(),
                "rank": rank,
                "world_size": world_size,
                "local_rank": local_rank,
                "device": str(device),
                "device_type": device.type,
                "backend": backend,
                "cpu_affinity": cpu_affinity,
                **visible,
            }
        )

    def write(self, record: dict[str, Any]) -> None:
        if self.stream is None:
            return
        self.stream.write(json.dumps({"time_ns": time.time_ns(), **record}, sort_keys=True) + "\n")

    def step(
        self,
        *,
        epoch: int,
        step: int,
        global_step: int,
        elapsed_seconds: float,
        batch: Any,
        module: torch.nn.Module,
        device: torch.device,
        loss: float,
        gradient_norm: float | None = None,
        parameter_update_norm: float | None = None,
        parameter_checksum: float | None = None,
        loss_metrics: dict[str, float] | None = None,
        data_seconds: float | None = None,
        forward_seconds: float | None = None,
        backward_opt_seconds: float | None = None,
    ) -> None:
        if self.stream is None:
            return
        edges = 0
        for submodule in module.modules():
            value = getattr(submodule, "last_num_edges", None)
            if value is not None:
                edges = int(value)
                break
        structures = batch.get_batch_size()
        atoms = int(batch.num_nodes)
        memory = {
            "peak_device_memory_bytes": 0,
            "reserved_device_memory_bytes": 0,
        }
        if device.type == "xpu":
            memory = {
                "peak_device_memory_bytes": int(torch.xpu.max_memory_allocated(device)),
                "reserved_device_memory_bytes": int(torch.xpu.memory_reserved(device)),
            }
        elif device.type == "cuda":
            memory = {
                "peak_device_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
                "reserved_device_memory_bytes": int(torch.cuda.memory_reserved(device)),
            }
        self.write(
            {
                "event": "optimizer_step",
                "epoch": epoch,
                "step": step,
                "global_step": global_step,
                "phase": "warmup" if global_step <= self.warmup_steps else "measurement",
                "elapsed_seconds": elapsed_seconds,
                "structures": int(structures),
                "atoms": atoms,
                "edges": edges,
                "loss": loss,
                "gradient_norm": gradient_norm,
                "parameter_update_norm": parameter_update_norm,
                "parameter_checksum": parameter_checksum,
                "data_seconds": data_seconds,
                "forward_seconds": forward_seconds,
                "backward_opt_seconds": backward_opt_seconds,
                "peak_host_memory_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
                "loss_metrics": loss_metrics or {},
                **memory,
            }
        )

    def close(self) -> None:
        if self.stream is not None:
            self.write({"event": "rank_finished"})
            self.stream.close()
            self.stream = None
