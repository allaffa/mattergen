from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from summarize_e5_matching_sensitivity import _completed_runs, _read_runs  # noqa: E402


def _write_run(root: Path, scale: bool, tolerance: str, suffix: str = "hash") -> Path:
    path = root / f"scale_{str(scale).lower()}_{tolerance}_{suffix}"
    path.mkdir(parents=True)
    (path / "status.json").write_text(json.dumps({"state": "complete", "scale": scale, "tolerance": tolerance}))
    pd.DataFrame([{"campaign": "C1", "scale": scale, "tolerance": tolerance}]).to_csv(path / "campaign_summary.csv", index=False)
    pd.DataFrame([{"campaign": "C1", "group_id": "g"}]).to_csv(path / "matching_groups.csv", index=False)
    pd.DataFrame([{"campaign": "C1", "queries": 1}]).to_csv(path / "novelty_groups.csv", index=False)
    pd.DataFrame([{"passed": True}]).to_csv(path / "baseline_reproduction.csv", index=False)
    return path


def test_completed_runs_reject_duplicate_settings(tmp_path):
    for scale in (True, False):
        for tolerance in ("tight", "default", "loose"):
            _write_run(tmp_path, scale, tolerance)
    _write_run(tmp_path, True, "default", "duplicate")
    with pytest.raises(RuntimeError, match="exactly six"):
        _completed_runs(tmp_path)


def test_read_runs_skips_empty_unscaled_baselines(tmp_path):
    runs = []
    for scale in (True, False):
        path = _write_run(tmp_path, scale, "default")
        if not scale:
            (path / "baseline_reproduction.csv").write_text("")
        runs.append(path)
    summaries, _, _, baselines = _read_runs(runs)
    assert len(summaries) == 2
    assert set(baselines.scale) == {True}
