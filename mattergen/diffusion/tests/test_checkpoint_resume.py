from unittest.mock import Mock

import torch

from mattergen.diffusion.native_ddp import (
    _load_checkpoint,
    _load_model_weights,
    _training_limit_reached,
)


def test_training_limit_reached_is_checked_before_more_updates():
    assert not _training_limit_reached(global_step=5, max_train_steps=0)
    assert not _training_limit_reached(global_step=4, max_train_steps=5)
    assert _training_limit_reached(global_step=5, max_train_steps=5)
    assert _training_limit_reached(global_step=6, max_train_steps=5)


def test_load_checkpoint_restores_full_resume_state(tmp_path):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0e-3)
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.5)
    before = torch.nn.Linear(2, 1)
    path = tmp_path / "checkpoint.ckpt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "optimizer_states": [optimizer.state_dict()],
            "scheduler_states": [scheduler.state_dict()],
            "epoch": 7,
            "batch_idx": 12,
            "global_step": 50,
            "best_metric": 1.25,
        },
        path,
    )
    saved_lr = optimizer.param_groups[0]["lr"]
    target_scheduler = Mock()
    target_optimizer = torch.optim.Adam(before.parameters(), lr=2.0e-3)
    loaded = _load_checkpoint(
        str(path),
        model_module=before,
        optimizer=target_optimizer,
        scheduler_cfgs=[{"scheduler": target_scheduler}],
    )
    assert loaded == (7, 13, 50, 1.25)
    assert target_optimizer.param_groups[0]["lr"] == saved_lr
    assert torch.equal(before.weight, model.weight)
    target_scheduler.load_state_dict.assert_called_once()


def test_load_model_weights_does_not_require_optimizer(tmp_path):
    model = torch.nn.Linear(2, 1)
    before = torch.nn.Linear(2, 1)
    path = tmp_path / "weights.ckpt"
    torch.save({"state_dict": model.state_dict()}, path)
    _load_model_weights(str(path), before)
    assert torch.equal(before.weight, model.weight)
