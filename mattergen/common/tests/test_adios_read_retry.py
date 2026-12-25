import numpy as np
import pytest
import torch

from mattergen.common.data.transform import symmetrize_lattice

adios_dataset = pytest.importorskip("mattergen.common.data.adiosDataset")


class _FlakyReader:
    """Minimal FileReader stand-in whose first `fail_times` reads raise an ADIOS2 error."""

    calls = 0

    def __init__(self, fail_times, message="[ADIOS2 EXCEPTION] couldn't read from file"):
        self.fail_times = fail_times
        self.message = message

    def read(self, variable, start, count):
        if _FlakyReader.calls < self.fail_times:
            _FlakyReader.calls += 1
            raise RuntimeError(self.message)
        if variable.endswith("variable_count"):
            return np.array([2])
        if variable.endswith("variable_offset"):
            return np.array([0])
        if variable.endswith("atomic_numbers"):
            return np.array([[1], [8]])
        if variable.endswith("cell"):
            return np.eye(3)
        return np.zeros((count[0], 3))

    def close(self):
        pass


def _make_dataset(monkeypatch, fail_times, message=None):
    _FlakyReader.calls = 0
    kwargs = {} if message is None else {"message": message}
    monkeypatch.setattr(
        adios_dataset.adios2, "FileReader", lambda _: _FlakyReader(fail_times, **kwargs)
    )
    monkeypatch.setattr(adios_dataset, "_READ_RETRY_BASE_DELAY", 0.0)
    monkeypatch.setattr(adios_dataset, "_READ_RETRIES", 3)
    ds = object.__new__(adios_dataset.HydraGNNAdiosCrystalDataset)
    ds.filename = "fake.bp"
    ds.label = "trainset"
    ds.property_names = set()
    ds.f = _FlakyReader(fail_times, **kwargs)
    ds.variables = {
        f"trainset/{k}": {"Shape": "4, 3"} for k in ("atomic_numbers", "pos", "cell")
    }
    return ds


def test_transient_adios_error_is_retried(monkeypatch):
    ds = _make_dataset(monkeypatch, fail_times=2)
    atomic_numbers, pos, cell, forces = ds._read_sample_with_retry(0)
    assert atomic_numbers.tolist() == [1, 8]
    assert pos.shape == (2, 3)
    assert forces is None


def test_persistent_adios_error_is_raised(monkeypatch):
    ds = _make_dataset(monkeypatch, fail_times=100)
    with pytest.raises(RuntimeError, match="ADIOS2"):
        ds._read_sample_with_retry(0)


def _fail_reopen(monkeypatch, reopen_failures):
    """First read fails; the next `reopen_failures` FileReader opens raise an ADIOS2 error."""
    ds = _make_dataset(monkeypatch, fail_times=1)
    opens = []
    sleeps = []

    def open_reader(_):
        opens.append(1)
        if len(opens) <= reopen_failures:
            raise RuntimeError("[ADIOS2 EXCEPTION] couldn't open file")
        return _FlakyReader(fail_times=1)

    monkeypatch.setattr(adios_dataset.adios2, "FileReader", open_reader)
    monkeypatch.setattr(adios_dataset, "_READ_RETRY_BASE_DELAY", 1.0)
    monkeypatch.setattr(adios_dataset.time, "sleep", sleeps.append)
    return ds, opens, sleeps


def test_transient_reopen_error_is_retried(monkeypatch):
    ds, opens, sleeps = _fail_reopen(monkeypatch, reopen_failures=1)
    atomic_numbers, _, _, _ = ds._read_sample_with_retry(0)
    assert atomic_numbers.tolist() == [1, 8]
    assert len(opens) == 2
    assert sleeps == [1.0, 2.0]


def test_persistent_reopen_error_is_raised(monkeypatch):
    ds, opens, sleeps = _fail_reopen(monkeypatch, reopen_failures=100)
    with pytest.raises(RuntimeError, match="couldn't open file"):
        ds._read_sample_with_retry(0)
    assert len(opens) == 3
    assert sleeps == [1.0, 2.0, 4.0]


def test_non_adios_error_is_not_retried(monkeypatch):
    ds = _make_dataset(monkeypatch, fail_times=1, message="shape mismatch")
    with pytest.raises(RuntimeError, match="shape mismatch"):
        ds._read_sample_with_retry(0)
    assert _FlakyReader.calls == 1


def test_loader_preserves_interatomic_distances(monkeypatch):
    """A triclinic cell must keep its geometry through the loader and symmetrize_lattice."""
    cell = np.array([[3.0, 0.0, 0.0], [1.2, 4.0, 0.0], [-0.7, 0.9, 5.0]], dtype=np.float32)
    frac = np.array([[0.1, 0.2, 0.3], [0.6, 0.5, 0.9]], dtype=np.float32)
    ds = _make_dataset(monkeypatch, fail_times=0)
    ds.n_samples = 1
    ds._reader_lock = adios_dataset.Lock()
    ds.transforms = [symmetrize_lattice]
    sample = (torch.tensor([1, 8]), torch.from_numpy(frac @ cell), torch.from_numpy(cell), None)
    monkeypatch.setattr(ds, "_read_sample", lambda _: sample)

    data = ds[0]

    np.testing.assert_allclose(data.pos.numpy(), frac, atol=1e-5)
    shifts = np.array(list(np.ndindex(3, 3, 3))) - 1
    offsets = frac[1] - frac[0] + shifts
    expected = np.linalg.norm(offsets @ cell, axis=1)
    actual = np.linalg.norm(offsets @ data.cell[0].numpy(), axis=1)
    np.testing.assert_allclose(actual, expected, rtol=1e-4)
