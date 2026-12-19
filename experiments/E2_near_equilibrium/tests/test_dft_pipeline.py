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


def test_epoch_check_rejects_partial_and_missing_ensembles(monkeypatch):
    import importlib.util
    import pandas as pd

    spec = importlib.util.spec_from_file_location("epoch_check", E2 / "scripts" / "epoch_check.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    ens = pd.DataFrame([{"sample_id": "S-0", "campaign": "C2", "n_mlip": 19},
                        {"sample_id": "S-1", "campaign": "C2", "n_mlip": 20}])
    with pytest.raises(RuntimeError, match="incomplete MLIP ensemble"):
        m.validate_ensemble_coverage(ens, {"C2": {"S-0", "S-1", "S-2"}})


def test_training_followup_preserves_comma_overrides():
    s = (E2.parents[1] / "job-frontier-mattergen-train-rocm711.sh").read_text()
    followup = s[s.index("if [[ \"${RESUBMITS_LEFT}\" -gt 0 ]]"):s.index("EXTRA_ARGS=")]
    assert "export TRAIN_OVERRIDES" in followup
    assert 'TRAIN_OVERRIDES="${TRAIN_OVERRIDES:-}"' not in followup
    assert '"--export=ALL"' not in followup


def test_analysis_rejects_incomplete_ensemble():
    import importlib.util
    import pandas as pd

    spec = importlib.util.spec_from_file_location("analyze_e2", E2 / "scripts" / "analyze_e2.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    data = pd.DataFrame([{"campaign": "C1", "sample_id": "S-0", "model": "a", "status": "ok", "finite": True},
                         {"campaign": "C1", "sample_id": "S-1", "model": "a", "status": "ok", "finite": True}])
    with pytest.raises(RuntimeError, match="E2 MLIP analysis"):
        m.validate_ensemble_coverage(data, {"C1": {"S-0", "S-1"}}, {"a", "b"}, "E2 MLIP analysis")


def test_epoch_manifest_list_includes_c3low_baseline():
    s = (E2 / "scripts" / "epoch_check.py").read_text()
    assert 'sample_manifest_c3low.csv' in s


def test_finalize_fails_fast():
    s = (E2 / "scripts" / "finalize.sh").read_text()
    assert s.splitlines()[2] == "set -euo pipefail"


def test_training_followup_uses_command_environment_for_counters():
    s = (E2.parents[1] / "job-frontier-mattergen-train-rocm711.sh").read_text()
    followup = s[s.index("if [[ \"${RESUBMITS_LEFT}\" -gt 0 ]]" ) : s.index("EXTRA_ARGS=")]
    assert 'export TRAIN_OVERRIDES OUTPUT_DIR CHECKPOINT_PATH' in followup
    assert 'RESUBMITS_LEFT=$((RESUBMITS_LEFT - 1)) RESET_SCHEDULERS=0' in followup
    assert "--export=ALL,RESUBMITS_LEFT" not in followup
    assert "--export=ALL" in followup


def test_expected_manifest_ids_skip_missing_paths_and_frames(tmp_path):
    import importlib.util
    import pandas as pd

    spec = importlib.util.spec_from_file_location("analyze_e2", E2 / "scripts" / "analyze_e2.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    rows = pd.DataFrame([
        {"sample_id": "S-0", "campaign": "C1", "generation_status": "success", "structure_path": "x.extxyz", "structure_frame": 0},
        {"sample_id": "S-1", "campaign": "C1", "generation_status": "success", "structure_path": "", "structure_frame": -1},
        {"sample_id": "S-2", "campaign": "C1", "generation_status": "success", "structure_path": pd.NA, "structure_frame": 0},
        {"sample_id": "S-3", "campaign": "C1", "generation_status": "failed", "structure_path": "x.extxyz", "structure_frame": 0},
    ])
    p = tmp_path / "manifest.csv"; rows.to_csv(p, index=False)
    assert m.expected_manifest_ids([p], {"C1"}) == {"C1": {"S-0"}}


def test_coverage_validator_ignores_rows_filtered_before_call():
    import importlib.util
    import pandas as pd

    spec = importlib.util.spec_from_file_location("analyze_e2", E2 / "scripts" / "analyze_e2.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    ml = pd.DataFrame([
        {"sample_id": "D-0", "campaign": "C1", "model": "a", "status": "ok", "finite": True},
        {"sample_id": "D-0", "campaign": "C1", "model": "b", "status": "ok", "finite": True},
        {"sample_id": "outside", "campaign": "C1", "model": "a", "status": "ok", "finite": True},
    ])
    scoped = ml[ml.sample_id.isin({"D-0"})]
    m.validate_ensemble_coverage(scoped, {"C1": {"D-0"}}, {"a", "b"}, "DFT subset")
