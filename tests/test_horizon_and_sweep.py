"""Hypothesis & exhaustive bounded rollback tests for Engine 1 (Horizon Automaton)."""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from stateshear.horizon.automaton import (
    HybridCacheConfig,
    enumerate_rollback_schedules,
    simulate_hybrid_schedule,
)
from stateshear.models import CacheOp, CacheOpKind, ShearCause, Verdict


@st.composite
def valid_schedules(draw: st.DrawFn, num_beams: int = 2) -> list[CacheOp]:
    prefix = draw(st.integers(min_value=2, max_value=5))
    ops: list[CacheOp] = [CacheOp(kind=CacheOpKind.PREFILL, num_tokens=prefix)]
    cur_len = prefix
    n_steps = draw(st.integers(min_value=1, max_value=6))
    for _ in range(n_steps):
        action = draw(st.sampled_from(["decode", "chunk", "crop", "reorder"]))
        if action == "decode":
            ops.append(CacheOp(kind=CacheOpKind.DECODE, num_tokens=1))
            cur_len += 1
        elif action == "chunk":
            k = draw(st.integers(min_value=2, max_value=4))
            ops.append(CacheOp(kind=CacheOpKind.CHUNK_STEP, num_tokens=k))
            cur_len += k
        elif action == "crop" and cur_len > 1:
            drop = draw(st.integers(min_value=1, max_value=min(3, cur_len - 1)))
            ops.append(CacheOp(kind=CacheOpKind.CROP, crop_delta=-drop))
            cur_len -= drop
        elif action == "reorder" and num_beams > 1:
            bidx = draw(st.lists(st.integers(min_value=0, max_value=num_beams - 1), min_size=num_beams, max_size=num_beams))
            ops.append(CacheOp(kind=CacheOpKind.REORDER_BEAMS, beam_indices=bidx))
    return ops


@given(sched=valid_schedules(num_beams=2))
@settings(max_examples=60, deadline=None)
def test_property_reference_hybrid_cache_always_proven(sched: list[CacheOp]) -> None:
    cfg = HybridCacheConfig(num_beams=2, recurrent_states_to_keep=None)
    verdict, causes, findings, _ = simulate_hybrid_schedule(sched, cfg)
    assert verdict == Verdict.PROVEN, f"Unexpected failure: {causes} {findings}"
    assert causes == []


def test_bounded_rollback_sweep_clean_vs_qwen3_next_k0() -> None:
    clean = enumerate_rollback_schedules(
        prefix_len=3,
        max_added_tokens=5,
        config=HybridCacheConfig(recurrent_states_to_keep=None),
    )
    assert clean.verdict == Verdict.BOUNDED
    assert clean.failing_schedules == 0
    assert clean.total_schedules == clean.passing_schedules

    buggy = enumerate_rollback_schedules(
        prefix_len=3,
        max_added_tokens=5,
        config=HybridCacheConfig(recurrent_states_to_keep=0),
    )
    assert buggy.verdict == Verdict.COUNTEREXAMPLE
    assert buggy.failing_schedules > 0
    assert ShearCause.HYBRID_HORIZON_SHEAR in buggy.causes
    assert ShearCause.REPORTED_LENGTH_LIE in buggy.causes
    assert len(buggy.first_counterexample) >= 2
