"""Tests for Engine 2 (Exact Fraction & ULP Semigroup) and Engine 3 (Conv1d Provenance)."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from stateshear.conv.provenance import (
    ConvTag,
    decode_conv_sentinel_bf16,
    encode_conv_sentinel_bf16,
    verify_conv_window_exact,
)
from stateshear.models import PaddingContract, ShearCause, Verdict
from stateshear.semigroup.prover import (
    compose_affine_exact,
    verify_chunk_vs_step_fp,
    verify_padding_stutter_identity,
    verify_semigroup_associativity_exact,
)


@given(
    n_steps=st.integers(min_value=2, max_value=6),
    vals=st.lists(st.integers(min_value=-5, max_value=5), min_size=36, max_size=36),
)
@settings(max_examples=50, deadline=None)
def test_property_exact_fraction_semigroup_associativity(n_steps: int, vals: list[int]) -> None:
    transitions: list[tuple[list[list[Fraction]], list[Fraction]]] = []
    ptr = 0
    for _ in range(n_steps):
        a = [
            [Fraction(vals[ptr], 4), Fraction(vals[ptr + 1], 4)],
            [Fraction(vals[ptr + 2], 4), Fraction(vals[ptr + 3], 4)],
        ]
        b = [Fraction(vals[ptr + 4], 4), Fraction(vals[ptr + 5], 4)]
        transitions.append((a, b))
        ptr = (ptr + 6) % len(vals)

    s0 = [Fraction(1, 2), Fraction(-1, 3)]
    a_all, b_all = compose_affine_exact(transitions)
    expected = [
        a_all[0][0] * s0[0] + a_all[0][1] * s0[1] + b_all[0],
        a_all[1][0] * s0[0] + a_all[1][1] * s0[1] + b_all[1],
    ]
    rep = verify_semigroup_associativity_exact(transitions, s0, expected)
    assert rep.verdict == Verdict.PROVEN

    corrupted = [expected[0] + Fraction(1, 1000), expected[1]]
    rep_bad = verify_semigroup_associativity_exact(transitions, s0, corrupted)
    assert rep_bad.verdict == Verdict.COUNTEREXAMPLE
    assert ShearCause.SEMIGROUP_ASSOCIATIVITY_DRIFT in rep_bad.causes


def test_ulp_chunk_vs_step_proven_grey_zone_counterexample_and_nonlinear() -> None:
    a = np.tile(np.eye(3, dtype=np.float64) * 0.8, (5, 1, 1))
    b = np.ones((5, 3), dtype=np.float64) * 0.4
    s0 = np.zeros(3, dtype=np.float64)
    ref = s0.copy()
    for t in range(5):
        ref = a[t] @ ref + b[t]

    r_ok = verify_chunk_vs_step_fp(a, b, s0, ref, working_dtype="float32")
    assert r_ok.verdict == Verdict.PROVEN
    env = float(r_ok.metadata["certified_envelope"])

    r_grey = verify_chunk_vs_step_fp(a, b, s0, ref + 3.0 * env, working_dtype="float32")
    assert r_grey.verdict == Verdict.UNKNOWN
    assert ShearCause.ULP_PRECISION_GREY_ZONE in r_grey.causes

    r_bad = verify_chunk_vs_step_fp(a, b, s0, ref + 20.0 * env, working_dtype="float32")
    assert r_bad.verdict == Verdict.COUNTEREXAMPLE
    assert ShearCause.SEMIGROUP_ASSOCIATIVITY_DRIFT in r_bad.causes

    r_nl = verify_chunk_vs_step_fp(a, b, s0, ref, is_linear_affine=False)
    assert r_nl.verdict == Verdict.UNKNOWN
    assert ShearCause.NONLINEAR_TRANSITION_UNMODELED in r_nl.causes


def test_bf16_crc16_conv_sentinel_roundtrip_and_single_bit_flip_rejected() -> None:
    tag = ConvTag(beam_id=17, active_pos=4095)
    vec = encode_conv_sentinel_bf16(tag, dim=96, amplitude=11.3137)
    assert decode_conv_sentinel_bf16(vec) == tag

    for idx in range(96):
        bad = vec.copy()
        bad[idx] *= -1.0
        assert decode_conv_sentinel_bf16(bad) is None, f"Bit flip at {idx} missed!"


def test_padding_contracts_and_conv_window_exact() -> None:
    mask = np.array([1, 1, 0], dtype=np.int64)
    rec_frozen = np.array([[0.0], [1.0], [2.0], [2.0]], dtype=np.float64)
    r_clean = verify_padding_stutter_identity(
        mask, recurrent_states=rec_frozen, contract=PaddingContract.ARBITRARY_MASK
    )
    assert r_clean.verdict == Verdict.PROVEN

    r_contract = verify_padding_stutter_identity(
        mask, recurrent_states=rec_frozen, contract=PaddingContract.LEFT_PAD_ONLY
    )
    assert r_contract.verdict == Verdict.CONTRACT_VIOLATION

    r_conv = verify_conv_window_exact(
        np.array([1, 1, 1, 1], dtype=np.int64),
        np.array([2, 3, 4], dtype=np.int64),
        kernel_size=4,
    )
    assert r_conv.verdict == Verdict.PROVEN
