"""Regression tests for the E3 report, analysis and MLIP job (issues found in the review of PR #18)."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

E3_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E3_ROOT / "scripts"))
import make_report  # noqa: E402, I001 - first: the scripts below put E1 and E2, which have their own make_report, on the path
import postprocess_corrected_v1  # noqa: E402, I001 - first: the scripts below put E1 and E2, which have their own make_report, on the path
import analyze_e3  # noqa: E402
import collect_dft_e3  # noqa: E402
import guidance_sweep  # noqa: E402


@pytest.fixture
def analysis(tmp_path):
    for name in ("dft_results.csv", "mlip_vs_dft_pairs.csv", "target_distribution.csv"):
        shutil.copy(E3_ROOT / "analysis" / name, tmp_path)
    return tmp_path


def test_dft_section_needs_every_requested_sample(analysis):
    assert make_report.dft_section(analysis)[1]
    results = pd.read_csv(analysis / "dft_results.csv")
    for campaign in ("C3f010_chemforcegen_nomask", "C3low_chemforcegen_nomask"):
        dropped = results[results.campaign == campaign].index[0]
        results.drop(index=dropped).to_csv(analysis / "dft_results.csv", index=False)
        assert make_report.dft_section(analysis) == ([], False)


def test_dft_section_rejects_unrequested_samples(analysis):
    results = pd.read_csv(analysis / "dft_results.csv")
    results.loc[0, "sample_id"] = "E3-C3f010-M1-99999"
    results.to_csv(analysis / "dft_results.csv", index=False)
    with pytest.raises(RuntimeError, match="unrequested"):
        make_report.dft_section(analysis)


def test_corrected_e3_force_summary_keeps_failed_evaluations():
    requested = pd.DataFrame([
        {"sample_id": "a", "campaign": "C3f100_chemforcegen_nomask", "system_id": "M1"},
        {"sample_id": "b", "campaign": "C3f100_chemforcegen_nomask", "system_id": "M1"},
    ])
    ensemble = pd.DataFrame([{"sample_id": "a", "force_rms": 1.0}])
    summary = postprocess_corrected_v1.summarize_e3_force(requested, ensemble).iloc[0]
    assert summary.n == 2
    assert summary.n_evaluated == 1
    assert summary.not_evaluable == 1
    assert summary.within_2x == 0.5


def test_chemical_fidelity_written_to_a_fresh_directory(tmp_path):
    analyze_e3.write_chemical_fidelity(tmp_path)
    assert len(pd.read_csv(tmp_path / "chemical_fidelity_by_force.csv")) == 32


def test_chained_mlip_job_keeps_its_inputs(tmp_path):
    matsim, tools = tmp_path / "matsim", tmp_path / "bin"
    (matsim / "deployments/aurora/setup").mkdir(parents=True)
    (matsim / "deployments/aurora/setup/aurora-module-stack.sh").write_text("load_aurora_xpu_modules() { :; }\n")
    tools.mkdir()
    for name, body in (("mpiexec", "exit 0"), ("qsub", f'printf "%s\\n" "$@" > {tmp_path}/qsub_args')):
        (tools / name).write_text(f"#!/bin/bash\n{body}\n")
        (tools / name).chmod(0o755)
    (tmp_path / "nodes").write_text("node0\n")
    env = {"PATH": f"{tools}:{os.environ['PATH']}", "USER": "test", "PBS_JOBID": "1.test", "PBS_NODEFILE": str(tmp_path / "nodes"),
           "REPO_ROOT": str(tmp_path), "E3_ROOT": str(tmp_path / "e3"), "MATSIM_ROOT": str(matsim), "MODELS": "a", "CHAIN_MODELS": "b:c",
           "MANIFESTS": "/m1.csv:/m2.csv", "ROOTS": "/r1:/r2", "OUT": str(tmp_path / "out"), "MIN_VOLUME_PER_ATOM": "0.5",
           "MATSIM_MACE_VENV": "/venv-mace", "MATSIM_FAIRCHEM_VENV": "/venv-uma"}
    subprocess.run(["bash", str(E3_ROOT / "jobs" / "e3_mlip_aurora.pbs")], env=env, check=True, capture_output=True)
    args = (tmp_path / "qsub_args").read_text().splitlines()
    passed = dict(item.split("=", 1) for item in args[args.index("-v") + 1].split(","))
    assert passed["MODELS"] == "b" and passed["CHAIN_MODELS"] == "c"
    kept = ("MANIFESTS", "ROOTS", "OUT", "MIN_VOLUME_PER_ATOM", "MATSIM_ROOT", "MATSIM_MACE_VENV", "MATSIM_FAIRCHEM_VENV")
    assert {k: passed[k] for k in kept} == {k: env[k] for k in kept}


def test_dft_section_needs_one_ensemble_pair_per_converged_result(analysis):
    pairs = pd.read_csv(analysis / "mlip_vs_dft_pairs.csv")
    ensemble = pairs.index[pairs.model == "ensemble-median"]
    for broken in (pairs.drop(index=ensemble[0]), pd.concat([pairs, pairs.loc[[ensemble[0]]]])):
        broken.to_csv(analysis / "mlip_vs_dft_pairs.csv", index=False)
        assert make_report.dft_section(analysis) == ([], False)


def test_dft_summary_matches_the_saved_pairs():
    saved = pd.read_csv(E3_ROOT / "analysis" / "mlip_vs_dft.csv").set_index("model")
    pairs = pd.read_csv(E3_ROOT / "analysis" / "mlip_vs_dft_pairs.csv")
    pd.testing.assert_frame_equal(collect_dft_e3.summarize_pairs(pairs).set_index("model"), saved, check_like=True)


def test_one_failed_mlip_makes_the_structure_a_miss(tmp_path):
    for i, model in enumerate(guidance_sweep.MODELS):
        (tmp_path / model / "c" / "M1").mkdir(parents=True)
        pd.DataFrame({"sample_id": ["x-0", "x-1"], "campaign": "c", "system_id": "M1", "chemical_outcome": "exact", "force_rms": 1.0,
                      "status": ["error" if i == 0 else "ok", "ok"], "finite": True}).to_csv(tmp_path / model / "c" / "M1" / "batch_0000.csv", index=False)
    assert guidance_sweep.load(tmp_path, {"c": (1.0, 3.0)}, False).force_rms.tolist() == [np.inf, 1.0]


def test_guidance_coverage_counts_absent_combinations():
    d = pd.DataFrame({"target": [0.1] * 1000, "scale": 1.0})
    guidance_sweep.check_coverage(d, [(0.1, 1.0)])
    with pytest.raises(RuntimeError, match="unexpected sample counts"):
        guidance_sweep.check_coverage(d, [(0.1, 1.0), (0.5, 1.0)])


def test_latex_captions_escape_underscores(tmp_path):
    from e1lib.analysis import write_diagnostic_tables

    rows = pd.read_csv(E3_ROOT / "analysis" / "summary_by_campaign_system_force_010_050.csv")
    write_diagnostic_tables(rows, tmp_path / "t.csv", tmp_path / "t.tex", "outcomes (force_010_050)", "tab:x")
    assert r"\caption{outcomes (force\_010\_050)}" in (tmp_path / "t.tex").read_text()
