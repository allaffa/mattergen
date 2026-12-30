import time

import torch
import pytest

from mattergen.common.utils.fault_injection import FaultInjector


def test_adios_fault_count_is_bounded(monkeypatch):
    monkeypatch.setenv("MATTERGEN_FAULT_SCENARIO", "adios_read")
    monkeypatch.setenv("MATTERGEN_FAULT_RANK", "0")
    monkeypatch.setenv("MATTERGEN_FAULT_STEP", "7")
    monkeypatch.setenv("MATTERGEN_FAULT_FAILURES", "2")
    fault = FaultInjector(0)
    fault.set_step(7)
    for number in (1, 2):
        with pytest.raises(RuntimeError, match=f"ADIOS2 injected read failure {number}/2"):
            fault.maybe_adios_read_failure()
    fault.maybe_adios_read_failure()


def test_gradient_hook_changes_only_target_step(monkeypatch):
    monkeypatch.setenv("MATTERGEN_FAULT_SCENARIO", "gradient_nan")
    monkeypatch.setenv("MATTERGEN_FAULT_RANK", "0")
    monkeypatch.setenv("MATTERGEN_FAULT_STEP", "3")
    model = torch.nn.Linear(2, 1)
    fault = FaultInjector(0)
    fault.install_gradient_hook(model)
    fault.set_step(2)
    model(torch.ones(1, 2)).sum().backward()
    assert torch.isfinite(model.weight.grad).all()
    model.zero_grad()
    fault.set_step(3)
    model(torch.ones(1, 2)).sum().backward()
    assert not torch.isfinite(model.weight.grad).all()


def test_delay_and_model_perturbation_are_rank_selected(monkeypatch):
    delays = []
    monkeypatch.setattr(time, "sleep", delays.append)
    monkeypatch.setenv("MATTERGEN_FAULT_SCENARIO", "model_inconsistency")
    monkeypatch.setenv("MATTERGEN_FAULT_RANK", "0")
    model = torch.nn.Linear(2, 1)
    before = model.weight.detach().clone()
    fault = FaultInjector(0)
    fault.maybe_perturb_model(model)
    fault.maybe_perturb_model(model)
    assert torch.count_nonzero(model.weight != before) == 1
    assert torch.max(torch.abs(model.weight - before)) == 1.0

    monkeypatch.setenv("MATTERGEN_FAULT_SCENARIO", "straggler")
    monkeypatch.setenv("MATTERGEN_FAULT_STEP", "4")
    monkeypatch.setenv("MATTERGEN_FAULT_DELAY_SECONDS", "0.25")
    delay_fault = FaultInjector(0)
    delay_fault.set_step(4)
    delay_fault.maybe_delay("batch_prepare")
    assert delays == [0.25]
