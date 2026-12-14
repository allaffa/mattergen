import json
import os
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import run_generation as RG
from e1lib import store
from e1lib.analysis import build_full_manifest, fidelity_table, requested_counts
from e1lib.chem import EXACT, MISSING_ONLY, UNEVALUABLE
from e1lib.metrics import summarize
from e1lib.plan import batches_of, build_system_plan, sample_id

CFG = {"plan_id": "T", "base_seed": 1, "n_samples_per_system": 4, "batch_size": 2, "max_attempts_per_batch": 2}
DIST = {"probabilities": {"4": 0.5, "6": 0.5}}


def plan(sids=("M4",), n=4, bs=2):
    return [r for sid in sids for r in build_system_plan(CFG, sid, DIST, n, bs)]


def fake_row(campaign, sid, idx, outcome=EXACT, status="success", valid=True, elements="C;Si", comp='{"C": 2, "Si": 2}'):
    row = {k: None for k in store.MANIFEST_COLUMNS}
    row.update(sample_id=sample_id("T", campaign, sid, idx), campaign=campaign, system_id=sid, requested_system="C-Si", generation_status=status,
               structural_valid=valid, structural_issues="", failure_reason="", chemical_outcome=outcome, generated_elements=elements,
               composition=comp, reduced_formula="CSi", missing_elements="", unwanted_elements="", num_atoms=4, batch_index=idx // 2)
    if status != "success":
        row.update(store.failed_row_fields("boom"))
    return row


def commit(results, campaign, sid, b, rows):
    final = store.batch_path(results, campaign, sid, b)
    tmp = final.with_name(final.name + ".tmp-1")
    tmp.mkdir(parents=True)
    (tmp / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    store.commit_batch(tmp, final)
    return final


# ---- failed generations and denominators -----------------------------------------------------
def test_failed_generations_stay_in_the_primary_denominator():
    rows = [fake_row("C1", "M4", 0), fake_row("C1", "M4", 1, outcome=MISSING_ONLY, elements="C"),
            fake_row("C1", "M4", 2, outcome=UNEVALUABLE, status="failed"), fake_row("C1", "M4", 3, outcome=UNEVALUABLE, status="not_completed")]
    rows[3].update(store.failed_row_fields("not_completed")); rows[3]["generation_status"] = "not_completed"
    s = summarize(pd.DataFrame(rows), {("C1", "M4"): 4}).iloc[0]
    assert s.n_requested == 4 and s.n_generated == 2 and s.n_generation_failures == 1 and s.n_not_completed == 1
    assert s.n_chemically_evaluable == 2 and s.n_exact == 1
    assert s.exact_rate == 0.25                      # exact / requested
    assert s.exact_rate_conditional == 0.5           # exact / evaluable
    assert s.n_exact + s.n_missing_only + s.n_unwanted_only + s.n_missing_and_unwanted + s.n_unevaluable_or_failed == s.n_requested


def test_requested_count_not_manifest_count_defines_the_denominator():
    s = summarize(pd.DataFrame([fake_row("C1", "M4", 0)]), {("C1", "M4"): 500}).iloc[0]
    assert s.n_requested == 500 and s.n_unaccounted == 499 and s.exact_rate == pytest.approx(1 / 500)


def test_structural_failures_are_recorded_separately_from_chemical_outcomes():
    rows = [fake_row("C1", "M4", 0, valid=False), fake_row("C1", "M4", 1)]
    s = summarize(pd.DataFrame(rows), {("C1", "M4"): 2}).iloc[0]
    assert s.n_structural_failures == 1 and s.n_structurally_valid == 1 and s.n_exact == 2


def test_fidelity_table_pooled_and_equal_weighted_rows():
    camps = ("C1", "C2")
    rows = []
    for c, k in (("C1", 2), ("C2", 4)):
        for sid in ("M4", "M6"):
            rows += [fake_row(c, sid, i, outcome=EXACT if i < k else MISSING_ONLY) for i in range(4)]
    man = pd.DataFrame(rows)
    s = summarize(man, {(c, sid): 4 for c in camps for sid in ("M4", "M6")})
    t = fidelity_table(s, man, "C1", "C2", n_boot=200).set_index("system_id")
    assert t.loc["ALL", "rate_a_pct"] == 50 and t.loc["ALL", "rate_b_pct"] == 100 and t.loc["ALL", "diff_pp"] == 50
    assert t.loc["MACRO", "rate_a_pct"] == 50 and t.loc["MACRO", "rate_b_pct"] == 100


# ---- commit / duplicate prevention / restart -------------------------------------------------
def test_commit_is_atomic_and_never_overwrites(tmp_path):
    commit(tmp_path, "C1", "M4", 0, [fake_row("C1", "M4", 0), fake_row("C1", "M4", 1)])
    final = store.batch_path(tmp_path, "C1", "M4", 0)
    assert store.is_complete(final)
    tmp = final.with_name(final.name + ".tmp-2")
    tmp.mkdir()
    (tmp / "manifest.jsonl").write_text("")
    with pytest.raises(FileExistsError):
        store.commit_batch(tmp, final)
    assert len(store.read_batch_manifest(final)) == 2


def test_incomplete_batches_are_ignored_and_duplicates_detected(tmp_path):
    commit(tmp_path, "C1", "M4", 0, [fake_row("C1", "M4", 0), fake_row("C1", "M4", 1)])
    partial = store.batch_path(tmp_path, "C1", "M4", 1)
    partial.mkdir(parents=True)
    (partial / "manifest.jsonl").write_text(json.dumps(fake_row("C1", "M4", 2)) + "\n")  # no DONE marker
    rows = store.collect_manifest_rows(tmp_path, ["C1"], ["M4"])
    assert [r["sample_id"] for r in rows] == ["T-C1-M4-00000", "T-C1-M4-00001"]
    dup = rows + [rows[0]]
    a = store.audit_manifest(dup, ["T-C1-M4-00000", "T-C1-M4-00001", "T-C1-M4-00002"])
    assert a["duplicates"] == ["T-C1-M4-00000"] and a["missing"] == ["T-C1-M4-00002"] and a["unexpected"] == []
    assert len(store.unique_rows(dup)) == 2


def test_claims_exclusive_and_stale_takeover(tmp_path):
    p = store.claim_path(tmp_path, "C1", "M4", 0)
    t1 = store.try_claim(p)
    assert t1 and not store.try_claim(p, stale_seconds=3600)
    old = time.time() - 7200
    os.utime(p, (old, old))
    t2 = store.try_claim(p, stale_seconds=3600)   # stale claim is taken over exactly once
    assert t2 and t2 != t1 and not store.try_claim(p, stale_seconds=3600)
    assert not store.heartbeat(p, t1)             # the displaced worker can no longer refresh ...
    store.release_claim(p, t1)                    # ... or release the new owner's claim
    assert p.exists() and store.heartbeat(p, t2)
    store.release_claim(p, t2)
    assert not p.exists() and store.try_claim(p)


def test_stale_takeover_is_serialized_and_rechecks_freshness(tmp_path):
    p = store.claim_path(tmp_path, "C1", "M4", 0)
    store.try_claim(p)
    old = time.time() - 7200
    os.utime(p, (old, old))
    lock = p.with_name(p.name + ".takeover")
    lock.write_text("other")                      # another worker is mid-takeover
    assert store.try_claim(p, stale_seconds=3600) is None
    lock.unlink()
    t = store.try_claim(p, stale_seconds=3600)
    assert t and not lock.exists()
    os.utime(lock.parent, None)
    lock.write_text("dead")                       # takeover lock left behind by a dead worker is cleared once stale
    os.utime(lock, (old, old))
    os.utime(p, (old, old))
    assert store.try_claim(p, stale_seconds=3600) and not lock.exists()


def test_block_offsets_for_block_sizes_that_do_not_divide_the_read_chunk(monkeypatch):
    import scan_omat24 as S
    rng = np.random.default_rng(0)
    nat = rng.integers(1, 30, size=12_345_678).astype(np.int32)

    class Reader:
        def __init__(self, path): pass
        def read(self, name, start, count, step_selection): return nat[start[0]: start[0] + count[0]]

    monkeypatch.setitem(__import__("sys").modules, "adios2", types.SimpleNamespace(FileReader=Reader))
    cs = np.concatenate([[0], np.cumsum(nat.astype(np.int64))])
    for block in (2_000_000, 3_000_000, 1_000_000, 7_000_000):
        offs, total = S.prefix_natoms_offsets("x", "trainset", nat.size, block)
        assert offs == [int(cs[b]) for b in range(0, nat.size, block)] and total == int(cs[-1])


# ---- aggregation across independent workers + restart through run_unit ------------------------
class FakeRT:
    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))

    def __init__(self, fail_first=0, fail_always=False):
        self.campaign, self.cfg, self.calls, self.fail_first, self.fail_always = "C1_mattergen", CFG, [], fail_first, fail_always
        self.model_key, self.ckpt, self.sampling_config_id = "m", {"checkpoint_path": "p", "sha256": "s"}, "x"

    def audit_conditioning(self, cond): return {"ok": True}
    def conditioning_batch(self, sid, n): return None

    def sample_batch(self, sid, rows, seed):
        self.calls.append(seed)
        if self.fail_always or len(self.calls) <= self.fail_first:
            raise RuntimeError("simulated numerical failure")
        return rows


@pytest.fixture
def patched(monkeypatch):
    def fake_write(rt, sid, rows, res, attempts, results_root, final_dir):
        tmp = final_dir.with_name(final_dir.name + ".tmp-x")
        tmp.mkdir(parents=True)
        (tmp / "manifest.jsonl").write_text("".join(json.dumps(fake_row(rt.campaign, sid, r["index"])) + "\n" for r in rows))
        store.commit_batch(tmp, final_dir)
        return [], {}
    monkeypatch.setattr(RG, "write_batch", fake_write)
    monkeypatch.setattr(RG, "write_campaign_provenance", lambda *a, **k: None)


def test_retry_uses_same_seed_is_logged_and_completed_batches_are_not_regenerated(tmp_path, patched):
    rows = batches_of(plan()[:])[0]
    rt = FakeRT(fail_first=1)
    assert RG.run_unit(rt, CFG, "M4", 0, rows, tmp_path, set(), False) == "generated"
    assert len(set(rt.calls)) == 1 and len(rt.calls) == 2                       # same seed on retry
    log = [json.loads(l) for l in open(store.system_root(tmp_path, "C1_mattergen", "M4") / "attempts.jsonl")]
    assert [a["status"] for a in log] == ["error", "success"]
    assert RG.run_unit(rt, CFG, "M4", 0, rows, tmp_path, set(), False) == "skipped_complete"   # restart
    assert len(rt.calls) == 2


def test_retry_failed_retires_a_failed_batch_only_while_holding_the_claim(tmp_path, patched):
    rows = batches_of(plan())[0]
    assert RG.run_unit(FakeRT(fail_always=True), CFG, "M4", 0, rows, tmp_path, set(), False) == "failed"
    cl = store.claim_path(tmp_path, "C1_mattergen", "M4", 0)
    other = store.try_claim(cl)                   # another retry worker holds the unit
    assert RG.run_unit(FakeRT(), CFG, "M4", 0, rows, tmp_path, set(), True) == "skipped_claimed"
    assert not (store.system_root(tmp_path, "C1_mattergen", "M4") / "retired").exists()
    store.release_claim(cl, other)
    assert RG.run_unit(FakeRT(), CFG, "M4", 0, rows, tmp_path, set(), True) == "generated"
    assert len(list((store.system_root(tmp_path, "C1_mattergen", "M4") / "retired").iterdir())) == 1
    assert RG.run_unit(FakeRT(), CFG, "M4", 0, rows, tmp_path, set(), True) == "skipped_complete"


def test_persistent_failure_is_recorded_per_sample_and_not_silently_dropped(tmp_path, patched):
    rows = batches_of(plan())[0]
    rt = FakeRT(fail_always=True)
    assert RG.run_unit(rt, CFG, "M4", 0, rows, tmp_path, set(), False) == "failed"
    got = store.read_batch_manifest(store.batch_path(tmp_path, "C1_mattergen", "M4", 0))
    assert len(got) == 2 and all(r["generation_status"] == "failed" and "simulated" in r["failure_reason"] for r in got)
    assert all(r["seed"] is not None for r in got)


def test_aggregation_across_independent_workers_and_missing_detection(tmp_path):
    p = plan(("M4", "M6"))
    # worker 1 finished M4 (both batches); worker 2 finished only batch 0 of M6; batch 1 of M6 missing
    commit(tmp_path, "C1_mattergen", "M4", 0, [fake_row("C1_mattergen", "M4", i) for i in (0, 1)])
    commit(tmp_path, "C1_mattergen", "M4", 1, [fake_row("C1_mattergen", "M4", i) for i in (2, 3)])
    commit(tmp_path, "C1_mattergen", "M6", 0, [fake_row("C1_mattergen", "M6", i) for i in (0, 1)])
    cfg = dict(CFG)
    man, audit = build_full_manifest(tmp_path, cfg, p, ["C1_mattergen"])
    assert len(man) == 8 and man.sample_id.is_unique
    assert audit["missing"] == ["T-C1-M6-00002", "T-C1-M6-00003"]
    s = summarize(man, requested_counts(p, ["C1_mattergen"])).set_index("system_id")
    assert s.loc["M4", "n_generated"] == 4 and s.loc["M6", "n_generated"] == 2 and s.loc["M6", "n_not_completed"] == 2
    assert s.loc["M6", "n_requested"] == 4
