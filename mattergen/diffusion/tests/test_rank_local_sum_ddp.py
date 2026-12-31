from __future__ import annotations

import logging
import os
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from mattergen.diffusion.corruption.multi_corruption import MultiCorruption
from mattergen.diffusion.corruption.sde_lib import VESDE
from mattergen.diffusion.data.batched_data import SimpleBatchedData
from mattergen.diffusion.losses import SummedFieldLoss
from mattergen.diffusion.native_ddp import (
    _NonFiniteGradientHookState,
    _mean_reduce_loss_and_metrics,
    _nonfinite_logging_allreduce_hook,
)


def _prediction_square_loss(*, score_model_output, **_):
    return score_model_output.square().reshape(-1)


def _rank_local_sum_worker(rank: int, init_file: str) -> None:
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
    )
    try:
        model = DistributedDataParallel(torch.nn.Linear(1, 1, bias=False))
        hook_state = _NonFiniteGradientHookState(rank)
        hook_state.set_batch(
            SimpleNamespace(
                sample_id=torch.tensor([rank]),
                structure_id=[f"sample-{rank}"],
            ),
            epoch=0,
            step=0,
            global_step=0,
        )
        model.register_comm_hook(hook_state, _nonfinite_logging_allreduce_hook)
        with torch.no_grad():
            model.module.weight.fill_(1.0)

        values = (
            torch.tensor([[1.0], [2.0]])
            if rank == 0
            else torch.tensor([[3.0], [4.0], [5.0]])
        )
        prediction = model(values)
        batch = SimpleBatchedData(data={"foo": values}, batch_idx={"foo": None})
        output = SimpleBatchedData(data={"foo": prediction}, batch_idx={"foo": None})
        loss_fn = SummedFieldLoss(
            loss_fns={"foo": _prediction_square_loss},
            model_targets={"foo": "score_times_std"},
            reduce="sum",
        )
        loss, fields = loss_fn(
            multi_corruption=MultiCorruption(sdes={"foo": VESDE()}),
            batch=batch,
            noisy_batch=batch,
            score_model_output=output,
            t=torch.ones(batch.get_batch_size()),
        )
        loss.backward()

        # rank sums are 5 and 50; DDP averages their gradients:
        # (2*5 + 2*50) / 2 = 55. A global sample mean would be 22.
        torch.testing.assert_close(model.module.weight.grad, torch.tensor([[55.0]]))

        reported = fields["foo"].detach().clone()
        dist.all_reduce(reported, op=dist.ReduceOp.SUM)
        reported /= dist.get_world_size()
        torch.testing.assert_close(reported, torch.tensor(27.5))
    finally:
        dist.destroy_process_group()


def test_ddp_averages_unequal_rank_local_sums(tmp_path):
    mp.spawn(
        _rank_local_sum_worker,
        args=(str(tmp_path / "ddp-init"),),
        nprocs=2,
        join=True,
    )


def _post_backward_sync_worker(rank: int, init_file: str) -> None:
    from mattergen.common.utils.distributed import PostBackwardGradientSync

    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2
    )
    try:
        module = torch.nn.Sequential(torch.nn.Linear(1, 1, bias=False), torch.nn.Linear(1, 1))
        with torch.no_grad():
            for parameter in module.parameters():
                parameter.fill_(float(rank + 1))
        model = PostBackwardGradientSync(module)
        for parameter in model.parameters():
            torch.testing.assert_close(parameter, torch.ones_like(parameter))

        values = (
            torch.tensor([[1.0], [2.0]])
            if rank == 0
            else torch.tensor([[3.0], [4.0], [5.0]])
        )
        if rank == 0:
            model.module[0](values).square().sum().backward()
        else:
            model(values).square().sum().backward()
        model.synchronize_gradients()

        # Rank 0 leaves the second layer unused; its zero gradients still enter the average.
        torch.testing.assert_close(module[0].weight.grad, torch.tensor([[67.0]]))
        torch.testing.assert_close(module[1].weight.grad, torch.tensor([[62.0]]))
        torch.testing.assert_close(module[1].bias.grad, torch.tensor([15.0]))

        extra = model.synchronize_gradients(torch.tensor([float(rank), 10.0 * rank]))
        torch.testing.assert_close(extra, torch.tensor([0.5, 5.0]))
        torch.testing.assert_close(module[0].weight.grad, torch.tensor([[67.0]]))
    finally:
        dist.destroy_process_group()


def test_post_backward_sync_averages_and_handles_unused_parameters(tmp_path):
    mp.spawn(
        _post_backward_sync_worker,
        args=(str(tmp_path / "post-backward-init"),),
        nprocs=2,
        join=True,
    )


def _metric_order_worker(rank: int, init_file: str) -> None:
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2
    )
    try:
        if rank == 0:
            metrics = {"a": torch.tensor(1.0), "b": torch.tensor(10.0)}
        else:
            metrics = {"b": torch.tensor(30.0), "a": torch.tensor(3.0)}
        loss, reduced = _mean_reduce_loss_and_metrics(
            torch.tensor(float(rank)), metrics, distributed=True
        )
        torch.testing.assert_close(loss, torch.tensor(0.5))
        torch.testing.assert_close(reduced["a"], torch.tensor(2.0))
        torch.testing.assert_close(reduced["b"], torch.tensor(20.0))
    finally:
        dist.destroy_process_group()


def test_metric_reduction_is_independent_of_key_order(tmp_path):
    mp.spawn(
        _metric_order_worker,
        args=(str(tmp_path / "ddp-init"),),
        nprocs=2,
        join=True,
    )


def test_nonfinite_hook_state_tracks_batch_samples():
    state = _NonFiniteGradientHookState(rank=17)
    state.set_batch(
        SimpleNamespace(
            sample_id=torch.tensor([7, 11]),
            structure_id=["structure-7", "structure-11"],
        ),
        epoch=2,
        step=5,
        global_step=105,
    )

    assert state.rank == 17
    assert state.sample_ids == [7, 11]
    assert state.structure_ids == ["structure-7", "structure-11"]
    assert state.epoch == 2
    assert state.step == 5
    assert state.global_step == 105


def test_nonfinite_hook_logs_rank_and_samples_once(monkeypatch, caplog):
    state = _NonFiniteGradientHookState(rank=17)
    state.set_batch(
        SimpleNamespace(
            sample_id=torch.tensor([7, 11]),
            structure_id=["structure-7", "structure-11"],
        ),
        epoch=2,
        step=5,
        global_step=105,
    )
    bucket = SimpleNamespace(
        buffer=lambda: torch.tensor([float("nan")]),
        index=lambda: 3,
    )
    expected = object()
    monkeypatch.setattr(
        "mattergen.diffusion.native_ddp.default_hooks.allreduce_hook",
        lambda process_group, grad_bucket: expected,
    )

    with caplog.at_level(logging.ERROR):
        assert _nonfinite_logging_allreduce_hook(state, bucket) is expected
        assert _nonfinite_logging_allreduce_hook(state, bucket) is expected
        assert not caplog.records
        state.flush()
        state.flush()

    messages = [record.message for record in caplog.records]
    assert len(messages) == 1
    assert "rank=17" in messages[0]
    assert "epoch=2 step=5 global_step=105 bucket=3" in messages[0]
    assert "sample_ids=[7, 11]" in messages[0]
    assert "structure_ids=['structure-7', 'structure-11']" in messages[0]
