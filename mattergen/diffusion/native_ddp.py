from __future__ import annotations

import logging
import os
import re
import socket
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
from omegaconf import DictConfig
import yaml

from mattergen.common.data.dataloader import build_split_dataloader
from mattergen.common.data.property_scalers import compute_property_scalers
from mattergen.common.utils import distributed as ddp_utils
from mattergen.common.utils.benchmark_telemetry import RankTelemetry
from mattergen.common.utils.fault_injection import FaultInjector
from mattergen.common.utils.rank_debug import trace_rank
from mattergen.diffusion.data.batched_data import BatchedData
from mattergen.diffusion.diffusion_module import DiffusionModule
from mattergen.diffusion.model_module import DiffusionModelModule
from mattergen.common.loss import MaterialsLoss


from mattergen.diffusion.training_components import (
    calc_loss,
)

logger = logging.getLogger(__name__)


def _training_limit_reached(global_step: int, max_train_steps: int) -> bool:
    return max_train_steps > 0 and global_step >= max_train_steps


def _rank_prefix(rank: int) -> str:
    return f"[rank={rank} host={os.uname().nodename}]"


class _NonFiniteGradientHookState:
    def __init__(self, rank: int):
        self.rank = rank
        self.process_group = dist.group.WORLD
        self.epoch = -1
        self.step = -1
        self.global_step = -1
        self.sample_ids: list[int] = []
        self.structure_ids: list[str] = []
        self.logged = False
        self.pending: list[tuple[int, torch.Tensor]] = []

    def flush(self) -> None:
        pending, self.pending = self.pending, []
        if self.logged:
            return
        for bucket_index, finite in pending:
            if not bool(finite.item()):
                logger.error(
                    "%s non-finite local gradient before all-reduce epoch=%s step=%s "
                    "global_step=%s bucket=%s sample_ids=%s structure_ids=%s",
                    _rank_prefix(self.rank),
                    self.epoch,
                    self.step,
                    self.global_step,
                    bucket_index,
                    self.sample_ids,
                    self.structure_ids,
                )
                self.logged = True
                return

    def set_batch(self, batch: Any, *, epoch: int, step: int, global_step: int) -> None:
        self.epoch = epoch
        self.step = step
        self.global_step = global_step
        sample_ids = getattr(batch, "sample_id", None)
        self.sample_ids = (
            sample_ids.detach().cpu().reshape(-1).tolist()
            if isinstance(sample_ids, torch.Tensor)
            else []
        )
        structure_ids = getattr(batch, "structure_id", None)
        self.structure_ids = [str(value) for value in structure_ids] if structure_ids else []
        self.logged = False


def _nonfinite_logging_allreduce_hook(
    state: _NonFiniteGradientHookState,
    bucket: dist.GradBucket,
) -> torch.futures.Future[torch.Tensor]:
    # Host sync inside the comm hook crashes on XPU (urEventWait); check is resolved in flush().
    if not state.logged:
        state.pending.append((bucket.index(), torch.isfinite(bucket.buffer()).all()))
    return default_hooks.allreduce_hook(state.process_group, bucket)


_nonfinite_logging_allreduce_hook.__annotations__["bucket"] = dist.GradBucket
_nonfinite_logging_allreduce_hook.__annotations__["return"] = torch.futures.Future[torch.Tensor]


def _selected_rank(rank: int, world_size: int) -> bool:
    # Keep logging volume under control.
    return rank in {0, 1, world_size - 1}

def _first_param_stats(module: torch.nn.Module) -> tuple[str, float, float]:
    for name, p in module.named_parameters():
        data = p.detach().float()
        return name, float(data.mean().item()), float(data.norm().item())
    return "<no-params>", 0.0, 0.0

def _model_checksum(module: torch.nn.Module) -> torch.Tensor:
    # Cheap scalar checksum for comparing parameters across ranks.
    device = next(module.parameters()).device
    s = torch.zeros(1, device=device, dtype=torch.float64)
    for p in module.parameters():
        s += p.detach().double().sum()
    return s

def _grad_checksum(module: torch.nn.Module) -> torch.Tensor:
    device = next(module.parameters()).device
    s = torch.zeros(1, device=device, dtype=torch.float64)
    for p in module.parameters():
        if p.grad is not None:
            s += p.grad.detach().double().sum()
    return s

def _grad_l2_norm(module: torch.nn.Module) -> float:
    total = 0.0
    for p in module.parameters():
        if p.grad is not None:
            g = p.grad.detach().float()
            total += float(torch.sum(g * g).item())
    return total ** 0.5

def _log_model_sync(module: torch.nn.Module, rank: int, world_size: int, tag: str) -> None:
    checksum = _model_checksum(module)
    gathered = [torch.zeros_like(checksum) for _ in range(world_size)]
    dist.all_gather(gathered, checksum)
    values = [float(x.item()) for x in gathered]
    if _selected_rank(rank, world_size):
        logger.info("%s %s model checksums across ranks: %s", _rank_prefix(rank), tag, values[:8] + (["..."] if len(values) > 8 else []))

def _log_grad_sync(module: torch.nn.Module, rank: int, world_size: int, tag: str) -> None:
    checksum = _grad_checksum(module)
    gathered = [torch.zeros_like(checksum) for _ in range(world_size)]
    dist.all_gather(gathered, checksum)
    values = [float(x.item()) for x in gathered]
    if _selected_rank(rank, world_size):
        logger.info("%s %s grad checksums across ranks: %s", _rank_prefix(rank), tag, values[:8] + (["..."] if len(values) > 8 else []))

def _ddp_collective_sanity(device: torch.device, rank: int, world_size: int) -> None:
    x = torch.tensor([float(rank)], device=device)
    dist.all_reduce(x, op=dist.ReduceOp.SUM)
    expected = world_size * (world_size - 1) / 2.0
    logger.info(
        "%s collective sanity: all_reduce(sum(rank))=%.1f expected=%.1f",
        _rank_prefix(rank),
        float(x.item()),
        expected,
    )


def _ddp_all_gather_preflight(
    device: torch.device,
    rank: int,
    world_size: int,
) -> None:
    """Exercise the small all-gather used by DDP before wrapping the model."""

    local_rank = torch.tensor([rank], dtype=torch.int64, device=device)
    gathered_ranks = torch.empty(world_size, dtype=torch.int64, device=device)
    trace_rank(
        "before_pre_ddp_all_gather",
        input_bytes=local_rank.numel() * local_rank.element_size(),
        gathered_bytes=gathered_ranks.numel() * gathered_ranks.element_size(),
        world_size=world_size,
    )
    dist.all_gather_into_tensor(gathered_ranks, local_rank)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "xpu":
        torch.xpu.synchronize(device)

    expected = torch.arange(world_size, dtype=torch.int64, device=device)
    if not torch.equal(gathered_ranks, expected):
        raise RuntimeError(
            "pre-DDP all_gather returned unexpected ranks: "
            f"{gathered_ranks.cpu().tolist()}"
        )
    trace_rank(
        "after_pre_ddp_all_gather",
        gathered_bytes=gathered_ranks.numel() * gathered_ranks.element_size(),
        world_size=world_size,
    )
    if _selected_rank(rank, world_size):
        logger.info(
            "%s pre-DDP all_gather validated %d ranks (%d bytes)",
            _rank_prefix(rank),
            world_size,
            gathered_ranks.numel() * gathered_ranks.element_size(),
        )


def _is_rank_zero(rank: int) -> bool:
    return rank == 0


def _to_device(batch: Any, device: torch.device):
    if hasattr(batch, "to"):
        return batch.to(device,non_blocking=True)
    return batch


def _mean_reduce(value: torch.Tensor, distributed: bool) -> torch.Tensor:
    if distributed:
        value = value.detach().clone()
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
        value = value / dist.get_world_size()
    return value


def _pack_loss_and_metrics(loss: torch.Tensor, metrics: dict, keys: tuple) -> torch.Tensor:
    return torch.stack([loss.detach().float()] + [metrics[k].detach().float() for k in keys])


def _mean_reduce_loss_and_metrics(
    loss: torch.Tensor, metrics: dict, distributed: bool
) -> tuple[torch.Tensor, dict]:
    # Single-element all-reduces are unreliable on XCCL; reduce loss with the metrics in one tensor.
    # Ranks may build metrics in different orders; the positional all-reduce needs a fixed one.
    keys = tuple(sorted(metrics))
    packed = _pack_loss_and_metrics(loss, metrics, keys)
    reduced = _mean_reduce(packed, distributed)
    # Per-element .item() on an XCCL result can abort in urEventWait (jobs 9295557, 9295721, 9295980).
    _device_synchronize(reduced.device)
    reduced = reduced.cpu()
    return reduced[0], dict(zip(keys, reduced[1:]))


def _device_synchronize(device: torch.device) -> None:
    if device.type == "xpu":
        torch.xpu.synchronize(device)
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def _empty_device_cache(device: torch.device) -> None:
    if device.type == "xpu":
        torch.xpu.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def _device_reserved_gb(device: torch.device) -> float:
    if device.type == "xpu":
        return torch.xpu.memory_reserved(device) / 2**30
    if device.type == "cuda":
        return torch.cuda.memory_reserved(device) / 2**30
    return 0.0


_STEP_TIMING_FIELDS = ("data", "forward", "backward_opt", "num_nodes", "reserved_gb")


def _log_step_timing(
    local: list[float], device: torch.device, distributed: bool, rank: int, epoch: int, step: int
) -> None:
    values = torch.tensor(local, dtype=torch.float32, device=device)
    if distributed:
        gathered = [torch.empty_like(values) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, values)
        table = torch.stack(gathered).cpu()
    else:
        table = values.cpu().unsqueeze(0)
    median = table.median(dim=0).values
    fwd = _STEP_TIMING_FIELDS.index("forward")
    if _is_rank_zero(rank):
        slowest = int(table[:, fwd].argmax())
        logger.info(
            "step_timing epoch=%s step=%s median %s | max %s | slowest_forward_rank=%s %s",
            epoch,
            step,
            " ".join(f"{k}={v:.3f}" for k, v in zip(_STEP_TIMING_FIELDS, median.tolist())),
            " ".join(f"{k}={v:.3f}" for k, v in zip(_STEP_TIMING_FIELDS, table.max(dim=0).values.tolist())),
            slowest,
            " ".join(f"{k}={v:.3f}" for k, v in zip(_STEP_TIMING_FIELDS, table[slowest].tolist())),
        )
    # Backward includes the gradient all-reduce, so only forward isolates a straggler's own compute.
    if local[fwd] > 1.5 * float(median[fwd]) + 0.5:
        logger.warning(
            "%s straggler host=%s ZE_AFFINITY_MASK=%s epoch=%s step=%s %s",
            _rank_prefix(rank),
            socket.gethostname(),
            os.environ.get("ZE_AFFINITY_MASK", ""),
            epoch,
            step,
            " ".join(f"{k}={v:.3f}" for k, v in zip(_STEP_TIMING_FIELDS, local)),
        )


def _format_cond_metrics(metrics: dict) -> str:
    parts = []
    for key in sorted(metrics):
        if not (key.startswith("cond/") and key.endswith("/loss_sum_on")):
            continue
        field = key[len("cond/") : -len("/loss_sum_on")]
        values = []
        for state in ("on", "off"):
            n = float(metrics[f"cond/{field}/n_{state}"])
            s = float(metrics[f"cond/{field}/loss_sum_{state}"])
            values.append(s / n if n > 0 else float("nan"))
        parts.append(f"{field}: cond={values[0]:.4f} uncond={values[1]:.4f} gap={values[1] - values[0]:+.4f}")
    return " | ".join(parts)


def _assert_equal_loader_lengths(loader: Any, device: torch.device, distributed: bool) -> None:
    """Fail before training if a fixed-step sampler disagrees across ranks."""

    sampler = getattr(loader, "batch_sampler", None)
    if not getattr(sampler, "is_streaming_node_budget", False) or not distributed:
        return
    local_length = torch.tensor([len(loader)], dtype=torch.int64, device=device)
    minimum = local_length.clone()
    maximum = local_length.clone()
    dist.all_reduce(minimum, op=dist.ReduceOp.MIN)
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    if int(minimum.item()) != int(maximum.item()):
        raise RuntimeError(
            "streaming_node_budget requires identical steps_per_epoch on all ranks; "
            f"observed range [{int(minimum.item())}, {int(maximum.item())}]"
        )


def _log_streaming_statistics(
    sampler: Any,
    *,
    device: torch.device,
    distributed: bool,
    rank: int,
) -> None:
    if not getattr(sampler, "is_streaming_node_budget", False):
        return
    stats = sampler.statistics()
    sums = torch.tensor(
        [
            stats.emitted_samples,
            stats.emitted_nodes,
            stats.traversal_boundaries,
            stats.deferred_samples,
            stats.oversized_samples,
            stats.skipped_samples,
            stats.node_count_requests,
            stats.node_count_cache_hits,
            stats.sample_materializations,
        ],
        dtype=torch.float64,
        device=device,
    )
    limits = torch.tensor(
        [stats.min_nodes, stats.max_nodes], dtype=torch.float64, device=device
    )
    utilization = torch.tensor(
        [stats.mean_utilization], dtype=torch.float64, device=device
    )
    if distributed:
        dist.all_reduce(sums, op=dist.ReduceOp.SUM)
        minimum = limits[:1].clone()
        maximum = limits[1:].clone()
        dist.all_reduce(minimum, op=dist.ReduceOp.MIN)
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
        limits = torch.cat([minimum, maximum])
        dist.all_reduce(utilization, op=dist.ReduceOp.SUM)
        utilization /= dist.get_world_size()

    if _is_rank_zero(rank):
        values = sums.tolist()
        logger.info(
            "streaming_sampler epoch=%s steps_per_rank=%s source=%s graphs=%s "
            "nodes=%s node_range=[%s,%s] utilization_mean=%.4f "
            "traversal_boundaries=%s deferred=%s oversized=%s skipped=%s "
            "count_requests=%s cache_hits=%s sample_materializations=%s",
            stats.training_epoch,
            stats.configured_steps,
            stats.node_count_source,
            int(values[0]),
            int(values[1]),
            int(limits[0].item()),
            int(limits[1].item()),
            float(utilization.item()),
            int(values[2]),
            int(values[3]),
            int(values[4]),
            int(values[5]),
            int(values[6]),
            int(values[7]),
            int(values[8]),
        )


def _parse_optimizers(configured: Any) -> tuple[torch.optim.Optimizer, list[dict[str, Any]]]:
    if isinstance(configured, torch.optim.Optimizer):
        return configured, []

    if isinstance(configured, (list, tuple)):
        if len(configured) == 2 and isinstance(configured[0], list):
            optimizers = configured[0]
            scheduler_cfgs = configured[1]
            if len(optimizers) != 1:
                raise ValueError("Native DDP scaffold supports exactly one optimizer.")
            return optimizers[0], scheduler_cfgs

    raise ValueError(f"Unsupported optimizer/scheduler configuration type: {type(configured)}")


def _step_schedulers(
    scheduler_cfgs: list[dict[str, Any]],
    when: str,
    val_loss: float | None = None,
    event_count: int | None = None,
    metrics: dict[str, float | None] | None = None,
):
    interval_aliases = {
        "step": "step",
        "steps": "step",
        "epoch": "epoch",
        "epochs": "epoch",
    }
    normalized_when = interval_aliases.get(when, when)
    for scheduler_cfg in scheduler_cfgs:
        scheduler = scheduler_cfg["scheduler"]
        interval = scheduler_cfg.get("interval", "epoch")
        normalized_interval = interval_aliases.get(str(interval), str(interval))
        if normalized_interval != normalized_when:
            continue

        frequency = int(scheduler_cfg.get("frequency", 1))
        if frequency <= 0:
            raise ValueError("Scheduler frequency must be positive.")

        # Optional activation windows let multiple schedulers run in sequence,
        # e.g. a step-based LinearLR warmup followed by ReduceLROnPlateau.
        # Bounds are inclusive and use the same one-based counter as
        # ``event_count`` (optimizer steps for a step scheduler).
        start_key = f"start_{normalized_interval}"
        end_key = f"end_{normalized_interval}"
        start_event = int(scheduler_cfg.get(start_key, 1))
        end_event_value = scheduler_cfg.get(end_key)
        end_event = int(end_event_value) if end_event_value is not None else None
        if start_event <= 0:
            raise ValueError(f"Scheduler {start_key} must be positive.")
        if end_event is not None and end_event < start_event:
            raise ValueError(f"Scheduler {end_key} must be >= {start_key}.")

        if event_count is not None:
            if event_count < start_event:
                continue
            if end_event is not None and event_count > end_event:
                continue
            active_event_count = event_count - start_event + 1
            if active_event_count % frequency != 0:
                continue

        monitor_key = scheduler_cfg.get("monitor")
        if monitor_key is not None:
            monitor_value = None
            if metrics is not None:
                monitor_value = metrics.get(str(monitor_key))
            elif str(monitor_key) == "loss_val":
                monitor_value = val_loss

            if monitor_value is None:
                continue
            scheduler.step(monitor_value)
        else:
            scheduler.step()


def _extract_checkpoint_cfg(trainer_cfg: DictConfig) -> dict[str, Any]:
    checkpoint_cfg = trainer_cfg.get("checkpoint")
    if checkpoint_cfg is not None:
        return {
            "monitor": checkpoint_cfg.get("monitor", "loss_val"),
            "mode": checkpoint_cfg.get("mode", "min"),
            "save_top_k": int(checkpoint_cfg.get("save_top_k", 1)),
            "save_last": bool(checkpoint_cfg.get("save_last", True)),
            "every_n_epochs": int(checkpoint_cfg.get("every_n_epochs", 1)),
            "every_n_train_steps": int(checkpoint_cfg.get("every_n_train_steps", 0)),
            "filename": checkpoint_cfg.get("filename", "{epoch}-{loss_val:.2f}"),
        }

    # Legacy Lightning-style callback config fallback.
    callbacks = trainer_cfg.get("callbacks", [])
    for callback_cfg in callbacks:
        if "ModelCheckpoint" in str(callback_cfg.get("_target_", "")):
            return {
                "monitor": callback_cfg.get("monitor", "loss_val"),
                "mode": callback_cfg.get("mode", "min"),
                "save_top_k": int(callback_cfg.get("save_top_k", 1)),
                "save_last": bool(callback_cfg.get("save_last", True)),
                "every_n_epochs": int(callback_cfg.get("every_n_epochs", 1)),
                "every_n_train_steps": int(callback_cfg.get("every_n_train_steps", 0)),
                "filename": callback_cfg.get("filename", "{epoch}-{loss_val:.2f}"),
            }
    return {
        "monitor": "loss_val",
        "mode": "min",
        "save_top_k": 1,
        "save_last": True,
        "every_n_epochs": 1,
        "every_n_train_steps": 0,
        "filename": "{epoch}-{loss_val:.2f}",
    }


def _extract_logger_cfg(trainer_cfg: DictConfig) -> dict[str, Any] | None:
    logger_cfg = trainer_cfg.get("logger")
    if logger_cfg is None:
        return None

    logger_type = str(logger_cfg.get("type", "")).lower()
    if logger_type == "wandb":
        return {
            "project": logger_cfg.get("project"),
            "job_type": logger_cfg.get("job_type"),
        }

    # Legacy Lightning-style logger config fallback.
    target = str(logger_cfg.get("_target_", ""))
    if "WandbLogger" not in target:
        return None
    return {
        "project": logger_cfg.get("project"),
        "job_type": logger_cfg.get("job_type"),
    }


def _format_checkpoint_name(pattern: str, epoch: int, metric_name: str, metric_value: float | None) -> str:
    metric_value = float("nan") if metric_value is None else metric_value
    out = pattern.replace("{epoch}", str(epoch))
    regex = re.compile(r"\{(" + re.escape(metric_name) + r")(:[^}]*)?\}")

    def repl(match: re.Match) -> str:
        fmt = match.group(2)
        if fmt:
            return format(metric_value, fmt[1:])
        return f"{metric_value}"

    return regex.sub(repl, out)


def _load_model_weights(ckpt_path: str, model_module: DiffusionModelModule[BatchedData]) -> None:
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    model_module.load_state_dict(checkpoint["state_dict"], strict=True)


def _load_checkpoint(
    ckpt_path: str,
    model_module: DiffusionModelModule[BatchedData],
    optimizer: torch.optim.Optimizer,
    scheduler_cfgs: list[dict[str, Any]],
    restore_scheduler_states: bool = True,
) -> tuple[int, int, int, float | None]:
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    model_module.load_state_dict(checkpoint["state_dict"], strict=True)

    optimizer_states = checkpoint.get("optimizer_states", [])
    if optimizer_states:
        optimizer.load_state_dict(optimizer_states[0])

    # Skipping lets a resumed run adopt a changed scheduler config; the LR still comes from the optimizer state.
    scheduler_states = checkpoint.get("scheduler_states", []) if restore_scheduler_states else []
    for scheduler_cfg, scheduler_state in zip(scheduler_cfgs, scheduler_states):
        scheduler_cfg["scheduler"].load_state_dict(scheduler_state)

    saved_epoch = int(checkpoint.get("epoch", -1))
    saved_batch_idx = int(checkpoint.get("batch_idx",-1))
    if saved_batch_idx >= 0:
        start_epoch = saved_epoch
        next_batch_idx = saved_batch_idx + 1
    else:
        start_epoch = saved_epoch + 1
        next_batch_idx = 0
    global_step = max(0,int(checkpoint.get("global_step",0)))
    best_metric = checkpoint.get("best_metric")
    return start_epoch, next_batch_idx, global_step, best_metric


def _save_config_yaml(config_dict: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "config.yaml"
    with config_path.open("w") as f:
        yaml.dump(config_dict, f)


def _save_checkpoint(
    output_dir: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    batch_idx: int,
    global_step: int,
    val_loss: float | None,
    config_dict: dict[str, Any],
    scheduler_cfgs: list[dict[str, Any]],
    ckpt_cfg: dict[str, Any],
    best_k: list[tuple[float, Path]],
    best_metric: float,
):
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metric_name = str(ckpt_cfg["monitor"])
    metric_value = val_loss
    ckpt_payload = {
        "epoch": epoch,
        "batch_idx": batch_idx,
        "global_step": global_step,
        "state_dict": model.state_dict(),
        "optimizer_states": [optimizer.state_dict()],
        "scheduler_states": [cfg["scheduler"].state_dict() for cfg in scheduler_cfgs],
        "best_metric": best_metric,
        "config": config_dict,
    }

    if ckpt_cfg["save_last"]:
        last_path = ckpt_dir / "last.ckpt"
        torch.save(ckpt_payload, last_path)

    if metric_value is None or int(ckpt_cfg["save_top_k"]) == 0:
        return

    filename = _format_checkpoint_name(str(ckpt_cfg["filename"]), epoch, metric_name, metric_value)
    if not filename.endswith(".ckpt"):
        filename = f"{filename}.ckpt"
    path = ckpt_dir / filename
    torch.save(ckpt_payload, path)

    best_k.append((metric_value, path))
    mode = str(ckpt_cfg["mode"])
    reverse = mode == "max"
    best_k.sort(key=lambda x: x[0], reverse=reverse)

    save_top_k = int(ckpt_cfg["save_top_k"])
    if save_top_k > 0:
        while len(best_k) > save_top_k:
            _, to_delete = best_k.pop()
            if to_delete.exists():
                to_delete.unlink()


def fit(
    *,
    model_module: DiffusionModelModule[BatchedData],
    datamodule: Any,
    trainer_cfg: DictConfig,
    native_cfg: DictConfig,
    config_dict: dict[str, Any],
    ckpt_path: str | None,
) -> None:
    # Bring up the process group with scheduler-aware env discovery. Honour
    # the legacy `native_trainer.distributed_backend` setting (use "auto" or
    # leave unset to let the helper pick the best backend for this host).
    backend_pref = native_cfg.get("distributed_backend", "auto") if native_cfg is not None else "auto"
    trace_rank("native_fit_entered", backend_preference=backend_pref)
    trace_rank("before_ddp_setup")
    world_size, rank = ddp_utils.setup_ddp(backend=backend_pref)
    trace_rank("after_ddp_setup", rank=rank, world_size=world_size)
    distributed = world_size > 1
    local_rank = ddp_utils.get_local_rank() if distributed else None
    telemetry = RankTelemetry()
    faults = FaultInjector(rank)
    debug_ddp = bool(native_cfg.get("debug_ddp", False))

    if distributed:
        logger.info("%s world_size=%s local_rank=%s", _rank_prefix(rank), world_size, local_rank)

    if rank == 0:
        logger.info("DDP setup: %s", ddp_utils.hostname_port_summary())

    trace_rank("before_device_binding", local_rank=local_rank)
    device = ddp_utils.resolve_device(local_rank)
    telemetry.initialize(
        rank=rank,
        world_size=world_size,
        local_rank=int(local_rank or 0),
        backend=dist.get_backend() if distributed else "single",
        device=device,
    )
    trace_rank(
        "after_device_binding",
        device=str(device),
        device_count=torch.cuda.device_count() if torch.cuda.is_available() else 0,
        device_name=(torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"),
        rocr_visible_devices=os.getenv("ROCR_VISIBLE_DEVICES"),
        slurm_localid=os.getenv("SLURM_LOCALID"),
    )
    if distributed and debug_ddp:
        _ddp_all_gather_preflight(device, rank, world_size)

    trace_rank("before_model_to_device")
    model_module = model_module.to(device)
    trace_rank("after_model_to_device")
    diffusion_module = model_module.diffusion_module
    model = diffusion_module

    trace_rank("before_first_param_stats")
    first_name, first_mean, first_norm = _first_param_stats(model)
    trace_rank("after_first_param_stats")
    logger.info(
        "%s pre-DDP first param: %s mean=%.6e norm=%.6e device=%s",
        _rank_prefix(rank),
        first_name,
        first_mean,
        first_norm,
        device,
    )


    if native_cfg.get("set_property_scalers", True):
        trace_rank("before_property_scalers")
        compute_property_scalers(datamodule=datamodule, property_embeddings=model.model.property_embeddings)
        if hasattr(model.model, "property_embeddings_adapt"):
            compute_property_scalers(
                datamodule=datamodule,
                property_embeddings=model.model.property_embeddings_adapt,
            )
        trace_rank("after_property_scalers")

    trace_rank("before_ddp_wrap")
    gradient_sync = str(native_cfg.get("gradient_sync", "ddp"))
    if gradient_sync not in {"ddp", "post_backward"}:
        raise ValueError(f"native_trainer.gradient_sync must be 'ddp' or 'post_backward'; got {gradient_sync!r}")
    if distributed and gradient_sync == "post_backward":
        model = ddp_utils.PostBackwardGradientSync(model)
    else:
        model = ddp_utils.wrap_ddp(
            model,
            device,
            find_unused_parameters=bool(native_cfg.get("find_unused_parameters", True)),
            sync_batch_norm=bool(native_cfg.get("sync_batch_norm", False)),
            static_graph=bool(native_cfg.get("static_graph", False)),
            gradient_as_bucket_view=bool(native_cfg.get("gradient_as_bucket_view", True)),
        )
    manual_gradient_sync = isinstance(model, ddp_utils.PostBackwardGradientSync)
    faults.install_gradient_hook(model.module if distributed else model)
    trace_rank("after_ddp_wrap")

    nonfinite_hook_state = None
    if (
        distributed
        and not manual_gradient_sync
        and bool(native_cfg.get("log_nonfinite_local_gradients", True))
    ):
        nonfinite_hook_state = _NonFiniteGradientHookState(rank)
        model.register_comm_hook(nonfinite_hook_state, _nonfinite_logging_allreduce_hook)

    if distributed:
        trace_rank("before_post_ddp_barrier")
        dist.barrier()
        trace_rank("after_post_ddp_barrier")
        trace_rank("before_post_ddp_all_reduce")
        _ddp_collective_sanity(device, rank, world_size)
        trace_rank("after_post_ddp_all_reduce")
        _log_model_sync(model.module, rank, world_size, tag="after_ddp_wrap")


    trace_rank("before_optimizer_creation")
    optimizer, scheduler_cfgs = _parse_optimizers(model_module.configure_optimizers())
    trace_rank("after_optimizer_creation")

    trace_rank("before_train_dataloader")
    train_loader, train_sampler = build_split_dataloader(
        datamodule,
        "train",
        distributed=distributed,
        shuffle=True,
    )
    if train_loader is None:
        raise ValueError("Native DDP requires a train dataloader.")
    trace_rank("after_train_dataloader", steps=len(train_loader))
    trace_rank("before_loader_length_collective")
    _assert_equal_loader_lengths(train_loader, device, distributed)
    trace_rank("after_loader_length_collective")
    if (
        ckpt_path is not None
        and getattr(train_sampler, "is_streaming_node_budget", False)
        and _is_rank_zero(rank)
    ):
        logger.warning(
            "Checkpoint loading does not restore streaming sampler state; "
            "training starts a fresh deterministic stream at the resumed epoch."
        )

    trace_rank("before_val_dataloader")
    val_loader, _ = build_split_dataloader(
        datamodule,
        "val",
        distributed=distributed,
        shuffle=False,
    )
    trace_rank("after_val_dataloader", steps=(len(val_loader) if val_loader is not None else 0))

    max_epochs = int(trainer_cfg.max_epochs)
    grad_clip = float(trainer_cfg.get("gradient_clip_val", 0.0))
    check_val_every_n_epoch = int(trainer_cfg.get("check_val_every_n_epoch", 1))
    use_amp = bool(native_cfg.get("use_amp", False))
    amp_dtype_name = native_cfg.get("amp_dtype", "float16")
    amp_dtype = torch.float16 if amp_dtype_name == "float16" else torch.bfloat16
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp and amp_dtype == torch.float16)
    ckpt_cfg = _extract_checkpoint_cfg(trainer_cfg)

    output_dir = Path(os.getcwd())
    if _is_rank_zero(rank):
        _save_config_yaml(config_dict=config_dict, output_dir=output_dir)

    wandb_run = None
    logger_cfg = _extract_logger_cfg(trainer_cfg)
    if _is_rank_zero(rank) and logger_cfg is not None:
        try:
            import wandb

            wandb_run = wandb.init(
                project=logger_cfg.get("project"),
                job_type=logger_cfg.get("job_type"),
                config=config_dict,
            )
        except Exception as e:
            logger.warning("WandB init failed, continuing without WandB logging: %s", e)

    best_val = float("inf")
    start_epoch = 0
    resume_batch_idx = 0
    global_step = 0
    restore_scheduler_states = bool(native_cfg.get("restore_scheduler_states", True))
    if ckpt_path is not None:
        checkpoint_load_mode = str(native_cfg.get("checkpoint_load_mode", "resume"))
        if checkpoint_load_mode == "weights_only":
            _load_model_weights(ckpt_path, model_module)
            if _is_rank_zero(rank):
                logger.info("Initialized native training weights from %s; optimizer and step state reset", ckpt_path)
        elif checkpoint_load_mode == "resume":
            start_epoch, resume_batch_idx, global_step, loaded_best = _load_checkpoint(
                ckpt_path,
                model_module=model_module,
                optimizer=optimizer,
                scheduler_cfgs=scheduler_cfgs,
                restore_scheduler_states=restore_scheduler_states,
            )
            if loaded_best is not None:
                best_val = float(loaded_best)
            if _is_rank_zero(rank):
                logger.info("Resumed native training from %s at epoch=%s batch=%s global_step=%s "
                            "lr=%s restore_scheduler_states=%s",
                            ckpt_path, start_epoch, resume_batch_idx, global_step,
                            optimizer.param_groups[0]["lr"], restore_scheduler_states)
        else:
            raise ValueError(
                "native_trainer.checkpoint_load_mode must be 'resume' or 'weights_only'; "
                f"got {checkpoint_load_mode!r}"
            )

    best_k: list[tuple[float, Path]] = []
    step_timing_every = int(native_cfg.get("step_timing_every_n_steps", 0))
    empty_cache_every = int(native_cfg.get("empty_cache_every_n_steps", 0))
    max_train_steps = int(native_cfg.get("max_train_steps", 0))
    stop_training = False
    numerical_diagnostics = os.environ.get("MATTERGEN_NUMERICAL_DIAGNOSTICS", "0") == "1"
    faults.set_step(global_step)
    stop_training = _training_limit_reached(global_step, max_train_steps)

    for epoch in range(start_epoch, max_epochs):
        if stop_training:
            break
        if epoch == start_epoch:
            trace_rank("first_epoch_entered", epoch=epoch)
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        model.train()
        train_loss_sum = 0.0
        train_steps = 0
        step_end = time.perf_counter()
        for step_idx, batch in enumerate(train_loader):
            faults.set_step(global_step)
            faults.maybe_perturb_model(model.module if distributed else model)
            faults.maybe_delay("batch_prepare")
            parameter_before = None
            if numerical_diagnostics:
                parameter_before = [
                    p.detach().clone()
                    for p in (model.module if distributed else model).parameters()
                ]
            # Makes sure we skip to right batch when starting from checkpoint
            if epoch == start_epoch and step_idx < resume_batch_idx:
                continue

            if empty_cache_every > 0 and step_idx % empty_cache_every == 0:
                _empty_device_cache(device)

            timed = step_timing_every > 0 and step_idx % step_timing_every == 0

            if step_idx == 0:
                trace_rank("first_train_batch_loaded")
            if nonfinite_hook_state is not None:
                nonfinite_hook_state.set_batch(
                    batch,
                    epoch=epoch,
                    step=step_idx,
                    global_step=global_step,
                )
            batch = _to_device(batch, device)
            if timed:
                _device_synchronize(device)
                t_data = time.perf_counter()
            if step_idx == 0:
                trace_rank("first_train_batch_on_device")
            optimizer.zero_grad(set_to_none=True)

            if step_idx == 0:
                trace_rank("before_first_forward")
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss, _metrics = model(batch)
            if timed:
                _device_synchronize(device)
                t_fwd = time.perf_counter()
            if step_idx == 0:
                trace_rank("after_first_forward")

            debug_steps = int(native_cfg.get("debug_ddp_steps", 2))

            if debug_ddp and step_idx < debug_steps:
                finite_loss = torch.isfinite(loss.detach()).item()
                logger.info("%s epoch=%s step=%s finite_loss=%s", _rank_prefix(rank), epoch, step_idx, finite_loss)


            if debug_ddp and step_idx < debug_steps:
                logger.info(
                    "%s epoch=%s step=%s local_loss=%.6f",
                    _rank_prefix(rank),
                    epoch,
                    step_idx,
                    float(loss.detach().item()),
                )

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                if manual_gradient_sync:
                    metric_keys = tuple(sorted(_metrics))
                    reduced_packed = model.synchronize_gradients(
                        _pack_loss_and_metrics(loss, _metrics, metric_keys)
                    )
                if nonfinite_hook_state is not None:
                    nonfinite_hook_state.flush()
                scaler.unscale_(optimizer)

                if debug_ddp and step_idx < debug_steps:
                    grad_norm = _grad_l2_norm(model.module if distributed else model)
                    logger.info(
                        "%s epoch=%s step=%s grad_norm_after_backward=%.6e",
                        _rank_prefix(rank),
                        epoch,
                        step_idx,
                        grad_norm,
                    )
                    if distributed:
                        _log_grad_sync(model.module, rank, world_size, tag=f"epoch={epoch}_step={step_idx}")

                if grad_clip > 0:
                    torch.nn.utils.clip_grad_value_(model.parameters(), grad_clip)

                scaler.step(optimizer)
                scaler.update()
            else:
                if step_idx == 0:
                    trace_rank("before_first_backward")
                loss.backward()
                if manual_gradient_sync:
                    metric_keys = tuple(sorted(_metrics))
                    reduced_packed = model.synchronize_gradients(
                        _pack_loss_and_metrics(loss, _metrics, metric_keys)
                    )
                if nonfinite_hook_state is not None:
                    nonfinite_hook_state.flush()
                if step_idx == 0:
                    trace_rank("after_first_backward")
                if faults.scenario == "gradient_nan" and faults.detect_nonfinite_gradients(
                    model.module if distributed else model
                ):
                    raise RuntimeError("coordinated termination: non-finite distributed gradient")

                if debug_ddp and step_idx < debug_steps:
                    grad_norm = _grad_l2_norm(model.module if distributed else model)
                    logger.info(
                        "%s epoch=%s step=%s grad_norm_after_backward=%.6e",
                        _rank_prefix(rank),
                        epoch,
                        step_idx,
                        grad_norm,
                    )
                    if distributed:
                        _log_grad_sync(model.module, rank, world_size, tag=f"epoch={epoch}_step={step_idx}")

                if grad_clip > 0:
                    torch.nn.utils.clip_grad_value_(model.parameters(), grad_clip)

                optimizer.step()
            if step_idx == 0:
                trace_rank("after_first_optimizer_step")
            if timed or telemetry.enabled:
                _device_synchronize(device)
                t_opt = time.perf_counter()
            if timed:
                _log_step_timing(
                    [
                        t_data - step_end,
                        t_fwd - t_data,
                        t_opt - t_fwd,
                        float(batch.num_nodes),
                        _device_reserved_gb(device),
                    ],
                    device,
                    distributed,
                    rank,
                    epoch,
                    step_idx,
                )

            if debug_ddp and distributed and step_idx < debug_steps:
                _log_model_sync(model.module, rank, world_size, tag=f"post_step_epoch={epoch}_step={step_idx}")


            for name, p in (model.module if distributed else model).named_parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    logger.warning("%s non-finite grad in %s", _rank_prefix(rank), name)
                    break


            if manual_gradient_sync:
                # The separate small metric all-reduce aborted in urEventWait on XCCL (job 9296465).
                reduced_packed = reduced_packed.cpu()
                reduced_loss = reduced_packed[0]
                reduced_metrics = dict(zip(metric_keys, reduced_packed[1:]))
            else:
                reduced_loss, reduced_metrics = _mean_reduce_loss_and_metrics(loss, _metrics, distributed)
            reduced_loss_value = float(reduced_loss.item())
            if telemetry.enabled:
                gradient_norm = (
                    _grad_l2_norm(model.module if distributed else model)
                    if numerical_diagnostics else None
                )
                parameter_update_norm = None
                if parameter_before is not None:
                    parameter_update_norm = sum(
                        float(((parameter - previous) ** 2).float().sum().item())
                        for parameter, previous in zip(
                            (model.module if distributed else model).parameters(), parameter_before
                        )
                    ) ** 0.5
                parameter_checksum = float(
                    _model_checksum(model.module if distributed else model).item()
                ) if numerical_diagnostics or faults.scenario == "model_inconsistency" else None
                telemetry.step(
                    epoch=epoch,
                    step=step_idx,
                    global_step=global_step + 1,
                    elapsed_seconds=t_opt - step_end,
                    batch=batch,
                    module=model_module,
                    device=device,
                    loss=reduced_loss_value,
                    gradient_norm=gradient_norm,
                    parameter_update_norm=parameter_update_norm,
                    parameter_checksum=parameter_checksum,
                    loss_metrics={
                        key: float(value.item()) for key, value in reduced_metrics.items()
                    },
                    data_seconds=(t_data - step_end) if timed else None,
                    forward_seconds=(t_fwd - t_data) if timed else None,
                    backward_opt_seconds=(t_opt - t_fwd) if timed else None,
                )
            _step_schedulers(
                scheduler_cfgs,
                when="step",
                event_count=global_step + 1,
                metrics={
                    "loss_train": reduced_loss_value,
                    "loss_train_step": reduced_loss_value,
                },
            )
            if debug_ddp and step_idx < debug_steps:
                logger.info(
                    "%s epoch=%s step=%s local_loss=%.6f reduced_loss=%.6f",
                    _rank_prefix(rank),
                    epoch,
                    step_idx,
                    float(loss.detach().item()),
                    reduced_loss_value,
                )

            train_loss_sum += reduced_loss_value
            train_steps += 1

            # Increment global step and save if required
            global_step += 1
            faults.set_step(global_step)
            every_n_train_steps = int(ckpt_cfg.get("every_n_train_steps", 0))
            should_save_step = ((every_n_train_steps > 0) and (global_step % every_n_train_steps == 0))
            if should_save_step:
                checkpoint_started = time.perf_counter() if _is_rank_zero(rank) else None
                if _is_rank_zero(rank):
                    logger.info(
                        "Saving step checkpoint at epoch=%s batch=%s global_step=%s",
                        epoch,
                        step_idx,
                        global_step,
                    )
                    _save_checkpoint(
                        output_dir=output_dir,
                        model=model_module,
                        optimizer=optimizer,
                        epoch=epoch,
                        batch_idx=step_idx,
                        global_step=global_step,
                        val_loss=None,
                        config_dict=config_dict,
                        scheduler_cfgs=scheduler_cfgs,
                        ckpt_cfg=ckpt_cfg,
                        best_k=best_k,
                        best_metric=best_val,
                    )
                    if telemetry.enabled and checkpoint_started is not None:
                        checkpoint_path = output_dir / "checkpoints" / "last.ckpt"
                        telemetry.write({
                            "event": "checkpoint_saved",
                            "global_step": global_step,
                            "elapsed_seconds": time.perf_counter() - checkpoint_started,
                            "bytes": checkpoint_path.stat().st_size if checkpoint_path.exists() else 0,
                        })

                if distributed:
                    dist.barrier()

            lr = optimizer.param_groups[0]['lr']

            should_log = step_idx % int(native_cfg.get("log_every_n_steps", 50)) == 0
            if should_log:
                if _is_rank_zero(rank):
                    logger.info(
                        "epoch=%s step=%s lr=%1.2e loss_train=%.6f pos_train=%.6f cell_train=%.6f  atom_train=%.6f",
                        epoch,
                        step_idx,
                        lr,
                        reduced_loss_value,
                        float(reduced_metrics.get("pos", torch.tensor(float("nan"))).item()),
                        float(reduced_metrics.get("cell", torch.tensor(float("nan"))).item()),
                        float(
                            reduced_metrics.get(
                                "atomic_numbers", torch.tensor(float("nan"))
                            ).item()
                        ),
                    )
                    cond_summary = _format_cond_metrics(reduced_metrics)
                    if cond_summary:
                        logger.info("epoch=%s step=%s cond_train %s", epoch, step_idx, cond_summary)
                    if wandb_run is not None:
                        wandb_run.log(
                            {"loss_train_step": reduced_loss_value, "epoch": epoch}
                        )
            faults.maybe_interrupt_training()
            step_end = time.perf_counter()
            if _training_limit_reached(global_step, max_train_steps):
                stop_training = True
                break

        if stop_training:
            break

        avg_train = train_loss_sum / max(train_steps, 1)
        _log_streaming_statistics(
            train_sampler,
            device=device,
            distributed=distributed,
            rank=rank,
        )
        val_loss = None

        lr = optimizer.param_groups[0]['lr']

        if val_loader is not None and ((epoch + 1) % check_val_every_n_epoch == 0):
            model.eval()
            val_loss_sum = 0.0
            val_steps = 0
            val_metrics = {'atomic_numbers':0,'pos':0,'cell':0}
            val_cond_metrics = {}
            with torch.no_grad():
                for batch in val_loader:
                    batch = _to_device(batch, device)
                    loss, _metrics = calc_loss(model.module, batch) if distributed else calc_loss(model, batch)
                    reduced_loss, reduced_val = _mean_reduce_loss_and_metrics(loss, _metrics, distributed)
                    val_metrics = {key:float(reduced_val[key].item())+val for key,val in val_metrics.items()}
                    for k in sorted(k for k in reduced_val if k.startswith("cond/")):
                        val_cond_metrics[k] = val_cond_metrics.get(k, 0.0) + float(reduced_val[k].item())
                    val_loss_sum += float(reduced_loss.item())
                    val_steps += 1
            val_loss = val_loss_sum / max(val_steps, 1)
            val_metrics = {key:val/max(val_steps,1) for key,val in val_metrics.items()}

        _step_schedulers(
            scheduler_cfgs,
            when="epoch",
            val_loss=val_loss,
            event_count=epoch + 1,
            metrics={"loss_train": avg_train, "loss_val": val_loss},
        )

        if _is_rank_zero(rank):
            logger.info(
                "epoch=%s lr=%1.2e loss_train=%.6f loss_val=%.6f pos_val=%.6f cell_val=%.6f  atom_val=%.6f",
                epoch,
                lr,
                avg_train,
                val_loss,
                val_metrics['pos'],
                val_metrics['cell'],
                val_metrics['atomic_numbers'],
            )
            if val_loss is not None:
                cond_summary = _format_cond_metrics(val_cond_metrics)
                if cond_summary:
                    logger.info("epoch=%s cond_val %s", epoch, cond_summary)
            if wandb_run is not None:
                metrics = {"loss_train": avg_train, "epoch": epoch}
                if val_loss is not None:
                    metrics["loss_val"] = val_loss
                wandb_run.log(metrics)

            every_n_epochs = int(ckpt_cfg["every_n_epochs"])
            should_checkpoint = (epoch + 1) % every_n_epochs == 0
            if val_loss is not None:
                if str(ckpt_cfg["mode"]) == "min":
                    best_val = min(best_val, val_loss)
                else:
                    best_val = max(best_val, val_loss)

            if should_checkpoint:
                _save_checkpoint(
                    output_dir=output_dir,
                    model=model_module,
                    optimizer=optimizer,
                    batch_idx=-1,
                    global_step=global_step,
                    epoch=epoch,
                    val_loss=val_loss,
                    config_dict=config_dict,
                    scheduler_cfgs=scheduler_cfgs,
                    ckpt_cfg=ckpt_cfg,
                    best_k=best_k,
                    best_metric=best_val,
                )

        if distributed and str(dist.get_backend()).lower() != "xccl":
            dist.barrier()

    close_sampler = getattr(train_sampler, "close", None)
    if callable(close_sampler):
        close_sampler()

    ddp_utils.cleanup()
    telemetry.close()

    if wandb_run is not None:
        wandb_run.finish()
