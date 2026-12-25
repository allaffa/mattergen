"""Regression tests for the E3 report, analysis and MLIP job (issues found in the review of PR #18)."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

E3_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E3_ROOT / "scripts"))
import analyze_e3  # noqa: E402
import make_report  # noqa: E402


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
           "MANIFESTS": "/m1.csv:/m2.csv", "ROOTS": "/r1:/r2", "OUT": str(tmp_path / "out"), "MIN_VOLUME_PER_ATOM": "0.5"}
    subprocess.run(["bash", str(E3_ROOT / "jobs" / "e3_mlip_aurora.pbs")], env=env, check=True, capture_output=True)
    args = (tmp_path / "qsub_args").read_text().splitlines()
    passed = dict(item.split("=", 1) for item in args[args.index("-v") + 1].split(","))
    assert passed["MODELS"] == "b" and passed["CHAIN_MODELS"] == "c"
    assert {k: passed[k] for k in ("MANIFESTS", "ROOTS", "OUT", "MIN_VOLUME_PER_ATOM")} == {k: env[k] for k in ("MANIFESTS", "ROOTS", "OUT", "MIN_VOLUME_PER_ATOM")}
