import torch

from mattergen.common.data.chemgraph import ChemGraph
from mattergen.common.data.collate import collate
from mattergen.common.utils.fault_injection import FaultInjector
from mattergen.diffusion.diffusion_module import DiffusionModule


def _sample(sample_id: int) -> ChemGraph:
    return ChemGraph(
        pos=torch.tensor([[0.1 * sample_id, 0.2, 0.3]]),
        cell=torch.eye(3).unsqueeze(0),
        atomic_numbers=torch.tensor([8]),
        num_atoms=torch.tensor([1]),
        num_nodes=1,
        sample_id=torch.tensor([sample_id]),
    )


class FakeModule(torch.nn.Module):
    def pre_corruption_fn(self, sample):
        return sample

    def _corrupt_batch(self, sample):
        return sample.replace(pos=sample.pos + torch.randn_like(sample.pos)), torch.rand(1)


def test_deterministic_corruption_depends_on_sample_id_and_step(monkeypatch):
    monkeypatch.setenv("MATTERGEN_CORRUPTION_SEED", "20261229")
    fake = FakeModule()
    method = DiffusionModule._corrupt_batch_deterministically.__get__(fake)
    fault = FaultInjector(0)
    clean = collate([_sample(10), _sample(11)])
    fault.set_step(4)
    transformed, noisy, timestep = method(clean)
    fault.set_step(4)
    transformed_again, noisy_again, timestep_again = method(clean)
    assert torch.equal(transformed.pos, transformed_again.pos)
    assert torch.equal(noisy.pos, noisy_again.pos)
    assert torch.equal(timestep, timestep_again)

    fault.set_step(5)
    _, changed, changed_timestep = method(clean)
    assert not torch.equal(noisy.pos, changed.pos)
    assert not torch.equal(timestep, changed_timestep)
