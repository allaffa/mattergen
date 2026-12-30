from torch.utils.data import SequentialSampler
from torch.utils.data.distributed import DistributedSampler


class Dataset:
    def __len__(self):
        return 10000


def first_global_batch(world_size: int, local_batch: int) -> set[int]:
    result = set()
    for rank in range(world_size):
        sampler = DistributedSampler(Dataset(), num_replicas=world_size, rank=rank, shuffle=True, seed=20261229)
        sampler.set_epoch(0)
        result.update(list(sampler)[:local_batch])
    return result


def test_s2_preserves_the_same_global_sample_ids():
    one_node = first_global_batch(12, 32)
    assert len(one_node) == 384
    for nodes, local_batch in ((2, 16), (4, 8), (8, 4), (16, 2), (32, 1)):
        candidate = first_global_batch(nodes * 12, local_batch)
        assert candidate == one_node
