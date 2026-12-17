import importlib.util
import os
import sys
from pathlib import Path

import pytest

E2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E2 / "scripts"))


def _load():
    spec = importlib.util.spec_from_file_location("make_vasp_inputs", E2 / "scripts" / "make_vasp_inputs.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_missing_potcar_leaves_no_incar(tmp_path, monkeypatch):
    from ase.build import bulk

    m = _load()
    monkeypatch.setattr(m, "POTCAR_DIR", tmp_path / "no_potcars")
    with pytest.raises(FileNotFoundError):
        m.write_inputs(bulk("Si"), tmp_path / "run", "S-0")
    assert not (tmp_path / "run" / "INCAR").exists()


def test_complete_input_set_ends_with_incar(tmp_path, monkeypatch):
    from ase.build import bulk

    m = _load()
    pot = tmp_path / "pots" / "Si"
    pot.mkdir(parents=True)
    (pot / "POTCAR").write_text("PAW_PBE Si\n")
    monkeypatch.setattr(m, "POTCAR_DIR", tmp_path / "pots")
    m.write_inputs(bulk("Si"), tmp_path / "run", "S-0")
    files = {p.name for p in (tmp_path / "run").iterdir()}
    assert {"POSCAR", "POTCAR", "meta.json", "INCAR"} <= files and "INCAR.tmp" not in files
    assert os.path.getmtime(tmp_path / "run" / "INCAR") >= os.path.getmtime(tmp_path / "run" / "POTCAR")


def test_vasp_queue_race():
    import subprocess

    r = subprocess.run(["bash", str(E2 / "tests" / "test_vasp_queue.sh")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
