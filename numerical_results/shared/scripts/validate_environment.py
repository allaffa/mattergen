from __future__ import annotations

import json
import os
import platform
import socket
from pathlib import Path

import adios2
import torch
import torch.distributed as dist

from mattergen.common.utils import distributed as ddp
from mattergen.common.utils.benchmark_telemetry import RankTelemetry


def main() -> None:
    world_size, rank = ddp.setup_ddp(backend="auto")
    local_rank = ddp.get_local_rank()
    device = ddp.resolve_device(local_rank)
    package = Path(__file__).resolve().parents[3]
    out = Path(os.environ["MATTERGEN_HARDWARE_METADATA_DIR"])
    telemetry = RankTelemetry()
    telemetry.initialize(
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        backend=str(dist.get_backend()),
        device=device,
    )

    imports = {}
    for name in ("torch_geometric", "torch_scatter", "torch_sparse", "torch_cluster", "mpi4py"):
        try:
            module = __import__(name)
            imports[name] = str(getattr(module, "__version__", "available"))
        except Exception as exc:
            imports[name] = f"ERROR: {type(exc).__name__}: {exc}"

    dataset = Path(package / "datasets" / "OMat24-v2.bp")
    reader = adios2.FileReader(str(dataset))
    variables = reader.available_variables()
    train_shape = variables["trainset/natoms"]["Shape"]
    reader.close()

    checkpoint = package / "experiments/E1_chemical_fidelity/checkpoints/chemforcegen_corrected_v1/checkpoints/last.ckpt"
    load_ok = False
    parameter_tensors = 0
    if rank == 0:
        payload = torch.load(checkpoint, map_location="cpu")
        parameter_tensors = len(payload["state_dict"])
        probe = out / "checkpoint_write_probe.pt"
        torch.save({"rank": rank, "global_step": int(payload["global_step"])}, probe)
        torch.load(probe, map_location="cpu")
        probe.unlink()
        load_ok = True
    dist.barrier()

    allocated = torch.tensor([1.0], device=device)
    dist.all_reduce(allocated)
    if rank == 0 and float(allocated.item()) != world_size:
        raise RuntimeError(f"collective mismatch: {allocated.item()} != {world_size}")
    dist.barrier()

    has_xpu = hasattr(torch, "xpu") and torch.xpu.is_available()
    has_cuda = torch.cuda.is_available()
    record = {
        "event": "environment_validation",
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "backend": str(dist.get_backend()),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "adios2_version": getattr(adios2, "__version__", "unknown"),
        "device": str(device),
        "xpu_available": has_xpu,
        "xpu_device_count": torch.xpu.device_count() if has_xpu else 0,
        "xpu_device_name": torch.xpu.get_device_name(device) if device.type == "xpu" and has_xpu else "",
        "cuda_available": has_cuda,
        "cuda_device_count": torch.cuda.device_count() if has_cuda else 0,
        "cuda_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" and has_cuda else "",
        "visible_devices": os.environ.get("ZE_AFFINITY_MASK", os.environ.get("ROCR_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", ""))),
        "imports": imports,
        "train_natoms_shape": train_shape,
        "checkpoint_load_write_ok": load_ok if rank == 0 else None,
        "checkpoint_tensors": parameter_tensors if rank == 0 else None,
    }
    (out / f"environment-rank-{rank:06d}.json").write_text(json.dumps(record, indent=2) + "\n")
    telemetry.close()
    ddp.cleanup()


if __name__ == "__main__":
    main()
