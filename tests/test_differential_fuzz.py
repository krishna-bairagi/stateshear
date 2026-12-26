"""Differential schedule fuzzing, captured `.npz` rollback verification, and pytest11 plugin tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from stateshear.cli import app
from stateshear.horizon.automaton import (
    HybridCacheConfig,
    enumerate_rollback_schedules,
    simulate_hybrid_schedule,
)
from stateshear.horizon.trace_verify import (
    verify_captured_rollback_arrays,
    verify_captured_rollback_npz,
)
from stateshear.models import CacheOp, CacheOpKind, LayerKind, ShearCause, Verdict


def _independent_oracle_predicts_shear(
    chunk_sizes: list[int],
    crop_delta: int,
    *,
    prefix_len: int,
    keep: int | None,
) -> bool:
    """Independent reference oracle for `prefill(prefix_len) -> chunks -> crop(crop_delta)`.

    Models the exact LIFO snapshot stack pop `history[-rollback]` used by
    `LinearAttentionLayer.crop(crop_delta)` under `recurrent_states_to_keep = keep`.
    """
    hist: list[int] = []
    t = 0
    for call_tokens in [prefix_len, *chunk_sizes]:
        if keep is None:
            for pos in range(t, t + call_tokens):
                hist.append(pos)
        else:
            hist.append(t)
            if call_tokens > 1 and keep > 0:
                start_keep = max(1, call_tokens - keep)
                for offset in range(start_keep, call_tokens):
                    hist.append(t + offset)
        t += call_tokens
    rollback = -crop_delta
    target = t - rollback
    if rollback > len(hist):
        return True
    return hist[-rollback] != target


def test_differential_2400_schedule_bounded_oracle_agreement() -> None:
    """Verify automaton agrees 100% with independent oracle across 2,400+ schedules & configs."""
    checked = 0
    for prefix_len in (2, 3, 4):
        for keep in (None, 0, 1, 2):
            # Generate all integer compositions of added tokens 1..6 (63 compositions)
            compositions: list[list[int]] = []
            for total_added in range(1, 7):
                stack: list[tuple[int, list[int]]] = [(total_added, [])]
                while stack:
                    rem, acc = stack.pop()
                    if rem == 0:
                        compositions.append(acc)
                        continue
                    for part in range(1, rem + 1):
                        stack.append((rem - part, [*acc, part]))

            cfg = HybridCacheConfig(recurrent_states_to_keep=keep)
            for chunks in compositions:
                total_len = prefix_len + sum(chunks)
                for rollback in range(1, min(5, total_len)):
                    ops = [CacheOp(kind=CacheOpKind.PREFILL, num_tokens=prefix_len)]
                    for sz in chunks:
                        ops.append(
                            CacheOp(
                                kind=CacheOpKind.DECODE if sz == 1 else CacheOpKind.CHUNK_STEP,
                                num_tokens=sz,
                            )
                        )
                    ops.append(CacheOp(kind=CacheOpKind.CROP, crop_delta=-rollback))
                    verdict, causes, _, _ = simulate_hybrid_schedule(ops, cfg)
                    expected_shear = _independent_oracle_predicts_shear(
                        chunks, -rollback, prefix_len=prefix_len, keep=keep
                    )
                    if expected_shear:
                        assert verdict == Verdict.COUNTEREXAMPLE
                        assert ShearCause.HYBRID_HORIZON_SHEAR in causes
                    else:
                        assert verdict == Verdict.PROVEN
                        assert causes == []
                    checked += 1

    assert checked >= 2500


def test_full_attention_only_config_never_shears_on_crop() -> None:
    """Pure full-attention KV cache (no recurrent layer) is BOUNDED-clean across all rollbacks."""
    cfg = HybridCacheConfig(
        layer_kinds=(LayerKind.FULL_ATTENTION, LayerKind.FULL_ATTENTION),
        recurrent_states_to_keep=0,
    )
    sweep = enumerate_rollback_schedules(prefix_len=3, max_added_tokens=5, config=cfg)
    assert sweep.verdict == Verdict.BOUNDED
    assert sweep.failing_schedules == 0
    assert sweep.total_schedules == 160


def test_captured_npz_rollback_verifier_clean_and_sheared_and_cli(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    rec_t5 = rng.normal(size=(2, 8, 8)).astype(np.float32)
    rec_t3 = rng.normal(size=(2, 8, 8)).astype(np.float32)
    conv_t5 = rng.normal(size=(2, 16, 4)).astype(np.float32)

    # Clean captured snapshot -> PROVEN
    clean_rep = verify_captured_rollback_arrays(
        kv_horizon=5,
        linear_reported_horizon=5,
        target_horizon=5,
        stale_horizon=3,
        rec_cropped=rec_t5.copy(),
        rec_ref_target=rec_t5,
        rec_ref_stale=rec_t3,
        conv_cropped=conv_t5.copy(),
        conv_ref_target=conv_t5,
    )
    assert clean_rep.verdict == Verdict.PROVEN
    assert clean_rep.causes == []

    # Sheared captured snapshot (KV=5, reported=5, conv=t5, rec=t3) -> COUNTEREXAMPLE
    npz_path = tmp_path / "sheared_snapshot.npz"
    np.savez(
        npz_path,
        kv_horizon=np.array(5),
        linear_reported_horizon=np.array(5),
        target_horizon=np.array(5),
        stale_horizon=np.array(3),
        rec_cropped=rec_t3,
        rec_ref_target=rec_t5,
        rec_ref_stale=rec_t3,
        conv_cropped=conv_t5,
        conv_ref_target=conv_t5,
    )
    rep = verify_captured_rollback_npz(npz_path)
    assert rep.verdict == Verdict.COUNTEREXAMPLE
    assert ShearCause.HYBRID_HORIZON_SHEAR in rep.causes
    assert ShearCause.CONV_RECURRENT_INTRA_SHEAR in rep.causes
    assert ShearCause.INSUFFICIENT_ROLLBACK_HISTORY in rep.causes
    assert ShearCause.REPORTED_LENGTH_LIE in rep.causes

    runner = CliRunner()
    res = runner.invoke(app, ["verify", str(npz_path), "--json"])
    assert res.exit_code == 1
    parsed = json.loads(res.stdout)
    assert parsed["verdict"] == "COUNTEREXAMPLE"

    # Also verify `.json` schedule via `stateshear verify`
    sched_path = tmp_path / "sched.json"
    sched_path.write_text(
        json.dumps(
            [
                {"kind": "prefill", "num_tokens": 3},
                {"kind": "chunk_step", "num_tokens": 3},
                {"kind": "crop", "crop_delta": -1},
            ]
        ),
        encoding="utf-8",
    )
    res_json = runner.invoke(app, ["verify", str(sched_path), "--keep", "1", "--json"])
    assert res_json.exit_code == 0
    assert json.loads(res_json.stdout)["verdict"] == "PROVEN"


def test_pytest11_plugin_fixtures_work_end_to_end(
    stateshear_assert_clean: Any,
    stateshear_assert_padding_frozen: Any,
    stateshear_assert_conv_provenance: Any,
    stateshear_config_factory: Any,
    stateshear_qwen3_shear_schedule: list[CacheOp],
) -> None:
    """Confirm pytest automatically loads the `stateshear` pytest11 plugin fixtures."""
    fixed_cfg = stateshear_config_factory(recurrent_states_to_keep=1)
    rep = stateshear_assert_clean(stateshear_qwen3_shear_schedule, fixed_cfg)
    assert rep.verdict == Verdict.PROVEN

    broken_cfg = stateshear_config_factory(recurrent_states_to_keep=0)
    with pytest.raises(AssertionError, match="HYBRID_HORIZON_SHEAR"):
        stateshear_assert_clean(stateshear_qwen3_shear_schedule, broken_cfg)

    mask = np.array([1, 1, 1, 0, 0], dtype=np.int64)
    rec = np.array(
        [
            [[0.0, 0.0]],
            [[1.0, 2.0]],
            [[2.0, 3.0]],
            [[3.0, 4.0]],
            [[3.0, 4.0]],
            [[3.0, 4.0]],
        ],
        dtype=np.float32,
    )
    pad_rep = stateshear_assert_padding_frozen(mask, recurrent_states=rec)
    assert pad_rep.verdict == Verdict.PROVEN

    conv_rep = stateshear_assert_conv_provenance(
        np.array([1, 1, 1, 1, 1], dtype=np.int64),
        np.array([3, 4, 5], dtype=np.int64),
        kernel_size=4,
    )
    assert conv_rep.verdict == Verdict.PROVEN
