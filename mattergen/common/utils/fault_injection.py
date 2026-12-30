from __future__ import annotations

import json
import os
import time
from pathlib import Path
from threading import Lock
from typing import Any

import torch
import torch.distributed as dist


_TRAINING_STEP = 0


def current_training_step() -> int:
    return _TRAINING_STEP


class FaultInjector:
    def __init__(self, rank: int) -> None:
        self.rank = int(rank)
        self.scenario = os.environ.get("MATTERGEN_FAULT_SCENARIO", "").strip().lower()
        self.target_rank = int(os.environ.get("MATTERGEN_FAULT_RANK", "1"))
        self.target_step = int(os.environ.get("MATTERGEN_FAULT_STEP", "0"))
        self.failure_count = int(os.environ.get("MATTERGEN_FAULT_FAILURES", "1"))
        self.delay_seconds = float(os.environ.get("MATTERGEN_FAULT_DELAY_SECONDS", "0"))
        self.current_step = 0
        self.count = 0
        self.parameter_changed = False
        self.gradient_changed = False
        self._lock = Lock()
        root = os.environ.get("MATTERGEN_BENCHMARK_DIR")
        self.log_path = Path(root) / f"fault-rank-{self.rank:06d}.jsonl" if root else None
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def enabled(self) -> bool:
        return bool(self.scenario)

    def _selected(self, scenario: str) -> bool:
        return self.scenario == scenario and self.rank == self.target_rank

    def event(self, action: str, **fields: Any) -> None:
        record = {
            "time_ns": time.time_ns(),
            "scenario": self.scenario,
            "action": action,
            "rank": self.rank,
            "target_rank": self.target_rank,
            "step": self.current_step,
            **fields,
        }
        if self.log_path is not None:
            with self._lock, self.log_path.open("a") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")

    def set_step(self, step: int) -> None:
        global _TRAINING_STEP
        self.current_step = int(step)
        _TRAINING_STEP = self.current_step

    def _refresh_rank_and_step(self) -> None:
        global _TRAINING_STEP
        if dist.is_available() and dist.is_initialized():
            self.rank = int(dist.get_rank())
        self.current_step = _TRAINING_STEP

    def maybe_adios_read_failure(self) -> None:
        self._refresh_rank_and_step()
        if not self._selected("adios_read") or self.current_step != self.target_step:
            return
        if self.count >= self.failure_count:
            return
        self.count += 1
        self.event("adios_read_injected", failure_number=self.count, failure_limit=self.failure_count)
        raise RuntimeError(f"ADIOS2 injected read failure {self.count}/{self.failure_count}")

    def install_gradient_hook(self, module: torch.nn.Module) -> None:
        if not self._selected("gradient_nan"):
            return
        parameter_name, parameter = next((name, value) for name, value in module.named_parameters() if value.requires_grad)

        def inject(gradient: torch.Tensor) -> torch.Tensor:
            if self.current_step == self.target_step and not self.gradient_changed:
                self.gradient_changed = True
                self.event("gradient_nan_injected", parameter=parameter_name)
                gradient = gradient.clone()
                gradient.reshape(-1)[0] = float("nan")
            return gradient

        parameter.register_hook(inject)

    def maybe_delay(self, stage: str) -> None:
        if not self._selected("straggler") or self.current_step != self.target_step:
            return
        self.event("delay_injected", stage=stage, delay_seconds=self.delay_seconds)
        time.sleep(self.delay_seconds)

    def maybe_perturb_model(self, module: torch.nn.Module) -> None:
        if (
            not self._selected("model_inconsistency")
            or self.current_step != self.target_step
            or self.parameter_changed
        ):
            return
        parameter_name, parameter = next((name, value) for name, value in module.named_parameters() if value.requires_grad)
        with torch.no_grad():
            parameter.reshape(-1)[0].add_(1.0)
        self.parameter_changed = True
        self.event("parameter_perturbed", parameter=parameter_name, delta=1.0)

    def maybe_interrupt_training(self) -> None:
        if self.scenario == "training_interrupt" and self.current_step == self.target_step:
            self.event("training_interrupted")
            raise RuntimeError(f"coordinated training interruption at global_step={self.current_step}")

    def detect_nonfinite_gradients(self, module: torch.nn.Module) -> bool:
        local_bad = any(p.grad is not None and not torch.isfinite(p.grad).all() for p in module.parameters())
        global_bad = torch.tensor(
            [float(int(local_bad))], dtype=torch.float32, device=next(module.parameters()).device
        )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(global_bad, op=dist.ReduceOp.SUM)
        if bool(global_bad.item()):
            self.event("nonfinite_gradient_detected", local=local_bad, global_detection=bool(global_bad.item()))
        return bool(global_bad.item())
