"""Adversarial regression tests for EVERY P0 & critical P1 finding from multi-model gstack /review.

Covers all bugs surfaced by Codex (`gpt-6.3-astra`) and Claude (`claude-sonnet-5-5`):
  - Engine 2 P0-1: 64D BF16 identity total state loss MUST return COUNTEREXAMPLE (never PROVEN!)
  - Engine 2 P0-2: Overflow (`inf <= inf`) & FP16 underflow MUST return UNKNOWN (never false PROVEN/CE!)
  - Engine 2 P0-3: Componentwise `diag(2, 0.5)` catches small-coordinate corruption hidden by L-inf!
  - Engine 2 P1: Exact rational rejects floats & extra columns; padding accepts bool masks, catches
    non-finite states, fixes `[1, 0, 1]` LEFT_PAD_ONLY witness index, catches fixed-point A!=I,B!=0!
  - Engine 3 P0: Exact 2D `(beam_id, active_pos)` Conv1d catches cross-beam contamination at identical
    positions; rejects `[2, -1]` masks; never mislabels unpadded corruption as PAD_CONV_SHIFT_EVICTION!
  - Engine 1 P0: Sliding window `w=2`, `PREFILL 3, CROP -1` -> PROVEN; latent unreordered beam history
    caught immediately on REORDER_BEAMS; vacuous `[PREFILL 0]` / `layer_kinds=()` -> UNKNOWN;
    `extra="forbid"` catches misspelled CacheOp fields; contract precedence aligned!
  - Trace Verifier P0: standalone `linear_reported_horizon != target` caught; `state_atol=nan`,
    `[[5.9]]`, `bool` horizon, `2**53 + 1` int64 precision, complex tensors, unpaired optional keys,
    empty arrays rejected; NaN `rec_cropped` returns COUNTEREXAMPLE (not uncaught exception)!
  - Reproducer P0 & ddmin P1: standalone reproducer under `python -I -S -O` preserves ALL causes
    across rollback, padding eviction, and beam-graft; true fixpoint 1-minimality on repeated crops!
  - Linter P1: docstring cannot suppress SS002; `x[beam_idx]` and read-only `reorder_cache` do NOT
    trigger SS004/SS002; 700-term deep AST `RecursionError` returns SS000 cleanly; `\x0c` line map!
  - CLI & SARIF P1: Rich markup injection `[/x]` exits 2 cleanly; `lint --fail-on warning` gates CI;
    `matrix --fail-on-issues` enforces strict exit precedence; SARIF `executionSuccessful=True`!
"""

from __future__ import annotations

import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from stateshear.cli import _aggregate_verdicts_exit, app
from stateshear.conv.provenance import (
    ConvTag,
    decode_conv_sentinel_bf16,
    encode_conv_sentinel_bf16,
    verify_conv_window_exact,
)
from stateshear.horizon.automaton import (
    HybridCacheConfig,
    enumerate_rollback_schedules,
    simulate_hybrid_schedule,
)
from stateshear.horizon.trace_verify import (
    verify_captured_rollback_arrays,
    verify_captured_rollback_npz,
)
from stateshear.lint.hybrid_linter import lint_source
from stateshear.minimizer.ddmin import minimize_failing_schedule
from stateshear.models import (
    CacheOp,
    CacheOpKind,
    LayerKind,
    PaddingContract,
    ShearCause,
    Verdict,
)
from stateshear.report.exports import render_html_report, verification_report_to_sarif
from stateshear.semigroup.prover import (
    verify_chunk_vs_step_fp,
    verify_padding_stutter_identity,
    verify_semigroup_associativity_exact,
)


def test_p0_bf16_64d_identity_total_state_loss_is_counterexample() -> None:
    """Codex P0-1: 64D identity losing 100% of its state in BF16 MUST be COUNTEREXAMPLE."""
    rep = verify_chunk_vs_step_fp(
        np.eye(64)[None, :, :],
        np.zeros((1, 64)),
        np.ones(64),
        np.zeros(64),
        working_dtype="bfloat16",
    )
    assert rep.verdict == Verdict.COUNTEREXAMPLE
    assert ShearCause.SEMIGROUP_ASSOCIATIVITY_DRIFT in rep.causes


def test_p0_fp_overflow_and_fp16_underflow_return_unknown() -> None:
    """Codex P0-2 & Claude P0-1: overflow (`inf <= inf`) & FP16 underflow MUST return UNKNOWN."""
    rep_ovf = verify_chunk_vs_step_fp(
        np.array([[[1e308]]]),
        np.array([[0.0]]),
        np.array([2.0]),
        np.array([0.0]),
        working_dtype="float64",
    )
    assert rep_ovf.verdict == Verdict.UNKNOWN
    assert ShearCause.ULP_PRECISION_GREY_ZONE in rep_ovf.causes

    rep_uf = verify_chunk_vs_step_fp(
        np.array([[[2.0**-13]], [[2.0**-13]], [[2.0**12]]]),
        np.zeros((3, 1)),
        np.array([2.0**15]),
        np.array([0.0]),
        working_dtype="float16",
    )
    assert rep_uf.verdict == Verdict.UNKNOWN
    assert ShearCause.ULP_PRECISION_GREY_ZONE in rep_uf.causes


def test_p0_componentwise_bound_catches_small_coordinate_corruption() -> None:
    """Claude P0-2: diag(2, 0.5) hides 16-order error in coord 1 under scalar L-inf; componentwise catches it!"""
    a = np.tile(np.diag([2.0, 0.5]), (40, 1, 1))
    b = np.zeros((40, 2))
    s0 = np.array([1.0, 1.0])
    obs = np.array([2.0**40, 1e4])
    rep = verify_chunk_vs_step_fp(a, b, s0, obs, working_dtype="float32")
    assert rep.verdict == Verdict.COUNTEREXAMPLE
    assert rep.metadata["worst_coord"] == 1


def test_p0_exact_fraction_rejects_floats_and_extra_columns_and_t0_no_crash() -> None:
    with pytest.raises(TypeError, match="exact int or Fraction"):
        verify_semigroup_associativity_exact(
            [([[1]], [0])],
            [1],
            [0.1],  # type: ignore[list-item]
        )
    with pytest.raises(ValueError, match="length"):
        verify_semigroup_associativity_exact(
            [([[Fraction(2), Fraction(3)]], [Fraction(0)])],
            [Fraction(1)],
        )
    rep_t0 = verify_chunk_vs_step_fp(
        np.zeros((0, 2, 2)),
        np.zeros((0, 2)),
        np.zeros(2),
        np.ones(2),
    )
    assert rep_t0.verdict == Verdict.UNKNOWN
    assert ShearCause.EMPTY_SCHEDULE in rep_t0.causes


def test_p0_padding_bool_mask_nonfinite_witness_index_and_fixed_point_operator() -> None:
    # Bool mask accepted
    rep_bool = verify_padding_stutter_identity(
        np.array([True, True, False]),
        recurrent_states=np.array([[0.0], [1.0], [2.0], [2.0]]),
    )
    assert rep_bool.verdict == Verdict.PROVEN

    # Identical infinities must NOT pass as PROVEN
    rep_inf = verify_padding_stutter_identity(
        np.array([1, 0]),
        recurrent_states=np.array([[0.0], [np.inf], [np.inf]]),
    )
    assert rep_inf.verdict == Verdict.COUNTEREXAMPLE

    # Interior zero [1, 0, 1] under LEFT_PAD_ONLY points to step_idx == 1 (not 3!)
    rep_int = verify_padding_stutter_identity(
        np.array([1, 0, 1]),
        recurrent_states=np.zeros((4, 1)),
        contract=PaddingContract.LEFT_PAD_ONLY,
    )
    assert rep_int.verdict == Verdict.CONTRACT_VIOLATION
    assert rep_int.findings[0].step_idx == 1

    # Fixed point S=2 with A=0.5, B=1 leaves S_t == S_{t-1} == 2, YET A != I and B != 0 -> caught!
    rep_fp = verify_padding_stutter_identity(
        np.array([1, 0]),
        recurrent_states=np.array([[0.0], [2.0], [2.0]]),
        effective_a=np.array([[[1.0]], [[0.5]]]),
        effective_b=np.array([[2.0], [1.0]]),
    )
    assert rep_fp.verdict == Verdict.COUNTEREXAMPLE
    assert ShearCause.PAD_NONZERO_DT_DECAY in rep_fp.causes
    assert ShearCause.PAD_UNMASKED_STATE_WRITE in rep_fp.causes


def test_p0_conv_provenance_2d_beam_id_invalid_mask_and_unpadded_attribution() -> None:
    # Codex P0-6: 2D (beam_id, active_pos) catches foreign beam with identical active ordinals!
    obs_wrong_beam = np.array([[0, 1], [0, 2], [0, 3]], dtype=np.int64)
    rep = verify_conv_window_exact(
        np.array([1, 1, 1], dtype=np.int64),
        obs_wrong_beam,
        kernel_size=4,
        beam_id=99,
    )
    assert rep.verdict == Verdict.COUNTEREXAMPLE
    assert ShearCause.BEAM_HISTORY_UNREORDERED in rep.causes

    # Invalid mask values [2, -1] rejected
    with pytest.raises(ValueError, match="only 0 and 1"):
        verify_conv_window_exact(np.array([2, -1]), np.array([0, 1, 2]), kernel_size=4)

    # Unpadded mask with corrupted trailing 0 -> CONV_PROVENANCE_MISMATCH (NOT PAD_CONV_SHIFT_EVICTION!)
    rep_unpad = verify_conv_window_exact(
        np.array([1, 1, 1, 1]),
        np.array([2, 3, 0]),
        kernel_size=4,
    )
    assert rep_unpad.verdict == Verdict.COUNTEREXAMPLE
    assert rep_unpad.causes == [ShearCause.CONV_PROVENANCE_MISMATCH]

    # Empty mask with wrong observed tags does not crash with step_idx=-1
    rep_empty = verify_conv_window_exact(np.array([], dtype=np.int64), np.array([1, 2, 3]), kernel_size=4)
    assert rep_empty.verdict == Verdict.COUNTEREXAMPLE
    assert rep_empty.findings[0].step_idx == 0

    # Amplitude boundary check + simulated BF16 rounding roundtrip
    with pytest.raises(ValueError, match="amplitude"):
        encode_conv_sentinel_bf16(ConvTag(beam_id=1, active_pos=2), amplitude=1e-5)
    vec = encode_conv_sentinel_bf16(ConvTag(beam_id=7, active_pos=512), dim=64, amplitude=4.0)
    # Simulate BF16 rounding (truncate low 16 mantissa bits of float32)
    u32 = vec.view(np.uint32)
    bf16_approx = (u32 & np.uint32(0xFFFF0000)).view(np.float32)
    assert decode_conv_sentinel_bf16(bf16_approx) == ConvTag(beam_id=7, active_pos=512)


def test_p0_automaton_sliding_window_latent_beam_history_vacuous_and_extra_forbid() -> None:
    # Claude P1-2: extra="forbid" catches misspelled fields
    with pytest.raises(ValidationError):
        CacheOp.model_validate({"kind": "crop", "crop_delat": -1})

    # Claude P0-4: sliding window w=2 with PREFILL 3, CROP -1 is PROVEN (not false mismatch!)
    v_sw, cs_sw, _, _ = simulate_hybrid_schedule(
        [
            CacheOp(kind=CacheOpKind.PREFILL, num_tokens=3),
            CacheOp(kind=CacheOpKind.CROP, crop_delta=-1),
        ],
        HybridCacheConfig(layer_kinds=(LayerKind.SLIDING_ATTENTION,), sliding_window=2),
    )
    assert v_sw == Verdict.PROVEN
    assert cs_sw == []

    # Claude P0-5: latent unreordered beam history caught IMMEDIATELY on REORDER_BEAMS (even without CROP!)
    v_lat, cs_lat, _, _ = simulate_hybrid_schedule(
        [
            CacheOp(kind=CacheOpKind.PREFILL, num_tokens=3),
            CacheOp(kind=CacheOpKind.REORDER_BEAMS, beam_indices=(1, 0)),
        ],
        HybridCacheConfig(num_beams=2, unreordered_beam_history=True),
    )
    assert v_lat == Verdict.COUNTEREXAMPLE
    assert ShearCause.BEAM_HISTORY_UNREORDERED in cs_lat

    # Claude P0-6: vacuous [PREFILL 0], [CROP 0], and layer_kinds=() return UNKNOWN!
    for sched, cfg in (
        ([CacheOp(kind=CacheOpKind.PREFILL, num_tokens=0)], HybridCacheConfig()),
        ([CacheOp(kind=CacheOpKind.CROP, crop_delta=0)], HybridCacheConfig()),
        ([CacheOp(kind=CacheOpKind.PREFILL, num_tokens=2)], HybridCacheConfig(layer_kinds=())),
    ):
        v_emp, cs_emp, _, _ = simulate_hybrid_schedule(sched, cfg)
        assert v_emp == Verdict.UNKNOWN
        assert cs_emp == [ShearCause.EMPTY_SCHEDULE]

    # Contract precedence aligned: LEFT_PAD_ONLY + right-pad -> CONTRACT_VIOLATION
    v_con, cs_con, _, _ = simulate_hybrid_schedule(
        [CacheOp(kind=CacheOpKind.PREFILL, num_tokens=3, attention_mask=(1, 1, 0))],
        HybridCacheConfig(
            right_pad_corrupts_conv=True,
            padding_contract=PaddingContract.LEFT_PAD_ONLY,
        ),
    )
    assert v_con == Verdict.CONTRACT_VIOLATION
    assert cs_con == [ShearCause.PADDING_CONTRACT_VIOLATION]

    # Negative sweep bounds raise ValueError
    with pytest.raises(ValueError):
        enumerate_rollback_schedules(prefix_len=3, max_added_tokens=0)


def test_p0_trace_verify_reported_lie_malformed_npz_int64_and_nan(tmp_path: Path) -> None:
    # Codex P0-3: standalone linear_reported_horizon=99 != target=5 caught even when tensors match!
    rep_lie = verify_captured_rollback_arrays(
        kv_horizon=5,
        linear_reported_horizon=99,
        target_horizon=5,
        stale_horizon=3,
        rec_cropped=np.array([1.0]),
        rec_ref_target=np.array([1.0]),
    )
    assert rep_lie.verdict == Verdict.COUNTEREXAMPLE
    assert ShearCause.REPORTED_LENGTH_LIE in rep_lie.causes

    # Codex P0-4: exact int64 comparison catches 2**53 vs 2**53 + 1!
    rep_i64 = verify_captured_rollback_arrays(
        kv_horizon=5,
        linear_reported_horizon=5,
        target_horizon=5,
        stale_horizon=3,
        rec_cropped=np.array([2**53 + 1], dtype=np.int64),
        rec_ref_target=np.array([2**53], dtype=np.int64),
        state_atol=0.0,
        state_rtol=0.0,
    )
    assert rep_i64.verdict == Verdict.COUNTEREXAMPLE

    # Claude P0-7: NaN in rec_cropped returns COUNTEREXAMPLE (not uncaught ValueError!)
    rep_nan = verify_captured_rollback_arrays(
        kv_horizon=5,
        linear_reported_horizon=5,
        target_horizon=5,
        stale_horizon=3,
        rec_cropped=np.array([np.nan]),
        rec_ref_target=np.array([1.0]),
    )
    assert rep_nan.verdict == Verdict.COUNTEREXAMPLE

    # Malformed tolerances, bool/float horizons, complex, empty, unpaired optional keys all raise!
    with pytest.raises(ValueError, match="state_atol"):
        verify_captured_rollback_arrays(
            kv_horizon=5,
            linear_reported_horizon=5,
            target_horizon=5,
            stale_horizon=3,
            rec_cropped=np.array([75.0]),
            rec_ref_target=np.array([1.0]),
            state_atol=float("nan"),
        )
    with pytest.raises(ValueError, match=r"complex|real numeric"):
        verify_captured_rollback_arrays(
            kv_horizon=5,
            linear_reported_horizon=5,
            target_horizon=5,
            stale_horizon=3,
            rec_cropped=np.array([1 + 1j]),
            rec_ref_target=np.array([1.0]),
        )
    with pytest.raises(ValueError, match="empty"):
        verify_captured_rollback_arrays(
            kv_horizon=5,
            linear_reported_horizon=5,
            target_horizon=5,
            stale_horizon=3,
            rec_cropped=np.array([]),
            rec_ref_target=np.array([]),
        )
    with pytest.raises(ValueError, match="both be provided"):
        verify_captured_rollback_arrays(
            kv_horizon=5,
            linear_reported_horizon=5,
            target_horizon=5,
            stale_horizon=3,
            rec_cropped=np.array([1.0]),
            rec_ref_target=np.array([1.0]),
            conv_cropped=np.array([np.nan]),
        )

    bad_npz = tmp_path / "bad_horizon.npz"
    np.savez(
        bad_npz,
        kv_horizon=np.array([[5.9]]),
        linear_reported_horizon=np.array(5),
        target_horizon=np.array(5),
        stale_horizon=np.array(3),
        rec_cropped=np.array([1.0]),
        rec_ref_target=np.array([1.0]),
    )
    with pytest.raises(ValueError, match="0-D scalar"):
        verify_captured_rollback_npz(bad_npz)


def test_p0_standalone_reproducer_preserves_all_causes_under_python_I_S_O(tmp_path: Path) -> None:
    """Codex P0-7 & P1-19: reproducers preserve ALL causes under `-I -S -O` + true 1-minimality."""
    # 1. Three-cause rollback shear
    res1 = minimize_failing_schedule(
        [
            CacheOp(kind=CacheOpKind.PREFILL, num_tokens=3),
            CacheOp(kind=CacheOpKind.CHUNK_STEP, num_tokens=3),
            CacheOp(kind=CacheOpKind.CROP, crop_delta=-1),
        ],
        HybridCacheConfig(recurrent_states_to_keep=0),
    )
    p1 = tmp_path / "repro_shear.py"
    p1.write_text(res1.reproducer_code, encoding="utf-8")
    run1 = subprocess.run([sys.executable, "-I", "-S", "-O", str(p1)], capture_output=True, text=True)
    assert run1.returncode == 1
    assert "CONV_RECURRENT_INTRA_SHEAR" in run1.stdout
    assert "HYBRID_HORIZON_SHEAR" in run1.stdout
    assert "REPORTED_LENGTH_LIE" in run1.stdout

    # 2. Padding eviction reproducer
    res2 = minimize_failing_schedule(
        [CacheOp(kind=CacheOpKind.PREFILL, num_tokens=5, attention_mask=(1, 1, 1, 0, 0))],
        HybridCacheConfig(right_pad_corrupts_conv=True),
    )
    p2 = tmp_path / "repro_pad.py"
    p2.write_text(res2.reproducer_code, encoding="utf-8")
    run2 = subprocess.run([sys.executable, "-I", "-S", "-O", str(p2)], capture_output=True, text=True)
    assert run2.returncode == 1
    assert "PAD_CONV_SHIFT_EVICTION" in run2.stdout

    # 3. Codex P1-19: true fixpoint 1-minimality on [prefill(2), chunk(4), crop(-4), crop(-1)]
    res3 = minimize_failing_schedule(
        [
            CacheOp(kind=CacheOpKind.PREFILL, num_tokens=2),
            CacheOp(kind=CacheOpKind.CHUNK_STEP, num_tokens=4),
            CacheOp(kind=CacheOpKind.CROP, crop_delta=-4),
            CacheOp(kind=CacheOpKind.CROP, crop_delta=-1),
        ],
        HybridCacheConfig(recurrent_states_to_keep=1),
    )
    assert res3.minimized_ops <= 3


def test_p1_linter_ast_accuracy_recursion_and_formfeed() -> None:
    # Docstring mentioning recurrent_states_history must NOT suppress SS002!
    doc_bypass = '''
class BadCache:
    def reorder_cache(self, beam_idx):
        """Does NOT touch recurrent_states_history even though mentioned here!"""
        self.conv_states = self.conv_states.index_select(0, beam_idx)
'''
    f_doc = lint_source(doc_bypass)
    assert any(f.rule_id == "SS002" for f in f_doc)

    # Advanced indexing `self.conv_states[beam_idx]` + history reorder must NOT trigger SS004 or SS002!
    clean_adv = '''
class GoodCache:
    def reorder_cache(self, beam_idx):
        self.conv_states = self.conv_states[beam_idx]
        self.recurrent_states_history = [h[beam_idx] for h in self.recurrent_states_history]
'''
    assert lint_source(clean_adv) == []

    # Read-only reorder_cache must NOT trigger SS002 or SS004!
    readonly = '''
class ReadOnly:
    def reorder_cache(self, beam_idx):
        return self.conv_states
'''
    assert lint_source(readonly) == []

    # 700-term deep addition must NOT crash with RecursionError (emits SS000 cleanly!)
    deep = "def f(a):\n    return " + " + ".join(["a"] * 1200) + "\n"
    f_deep = lint_source(deep)
    assert all(f.rule_id == "SS000" for f in f_deep)

    # Form feed `\x0c` does not shift snippet line mapping
    ff_src = "x = 1\x0c\ndef reorder_cache(self, beam_idx):\n    self.conv_states = self.conv_states.index_select(0, beam_idx)\n"
    f_ff = lint_source(ff_src)
    assert any(f.rule_id == "SS002" and "def reorder_cache" in f.snippet for f in f_ff)


def test_p1_cli_markup_safety_lint_fail_on_sarif_and_matrix_precedence(tmp_path: Path) -> None:
    runner = CliRunner()

    # Invalid JSON/Pydantic error containing brackets `[type=...]` never triggers Rich MarkupError
    bad_json = tmp_path / "bad.json"
    bad_json.write_text('[{"kind": "invalid[/x]"}]', encoding="utf-8")
    r_bad = runner.invoke(app, ["verify", str(bad_json)])
    assert r_bad.exit_code == 2

    # `--state-atol nan` rejected with exit code 2
    npz_ok = tmp_path / "ok.npz"
    np.savez(
        npz_ok,
        kv_horizon=np.array(5),
        linear_reported_horizon=np.array(5),
        target_horizon=np.array(5),
        stale_horizon=np.array(3),
        rec_cropped=np.array([10.0]),
        rec_ref_target=np.array([1.0]),
    )
    r_nan = runner.invoke(app, ["verify", str(npz_ok), "--state-atol", "nan"])
    assert r_nan.exit_code == 2

    # `lint --fail-on warning` exits 1 on warning-only findings
    warn_py = tmp_path / "warn_cache.py"
    warn_py.write_text(
        "class C:\n    def reorder_cache(self, b):\n        self.conv_states = self.conv_states.index_select(0, b)\n",
        encoding="utf-8",
    )
    r_warn0 = runner.invoke(app, ["lint", str(warn_py)])
    assert r_warn0.exit_code == 0
    r_warn1 = runner.invoke(app, ["lint", str(warn_py), "--fail-on", "warning"])
    assert r_warn1.exit_code == 1

    # Aggregate verdict precedence: 1 > 4 > 3 > 0
    assert _aggregate_verdicts_exit([Verdict.PROVEN, Verdict.UNKNOWN, Verdict.CONTRACT_VIOLATION, Verdict.COUNTEREXAMPLE]) == 1
    assert _aggregate_verdicts_exit([Verdict.PROVEN, Verdict.UNKNOWN, Verdict.CONTRACT_VIOLATION]) == 4
    assert _aggregate_verdicts_exit([Verdict.PROVEN, Verdict.UNKNOWN]) == 3
    assert _aggregate_verdicts_exit([Verdict.PROVEN, Verdict.BOUNDED]) == 0

    # SARIF executionSuccessful=True on completed verification with findings, HTML includes substates
    rep = verify_captured_rollback_arrays(
        kv_horizon=5,
        linear_reported_horizon=5,
        target_horizon=5,
        stale_horizon=3,
        rec_cropped=np.array([0.0]),
        rec_ref_target=np.array([1.0]),
    )
    sarif = verification_report_to_sarif(rep, artifact_uri="snap.npz")
    assert sarif["runs"][0]["invocations"][0]["executionSuccessful"] is True
    html_doc = render_html_report(rep)
    assert "Substate Horizons" in html_doc
    assert "HYBRID_HORIZON_SHEAR" in html_doc
