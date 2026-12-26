"""StateShearBench: 26-case deterministic hybrid SSM / linear-attention cache benchmark suite.

Breakdown:
  - 14 COUNTEREXAMPLE cases (Engine 1 horizon/lineage/beam + Engine 2 semigroup/padding + Engine 3 Conv1d)
  -  6 PROVEN / BOUNDED clean controls (0% false positives across rollback, reorder, exact Fraction,
     ULP-bounded BF16/FP32 scans, BF16 CRC-16 Conv1d, bounded partition sweep)
  -  4 UNKNOWN epistemic-honesty cases (nonlinear RNN, ULP precision grey zone, empty schedule,
     opaque unobserved kernel)
  -  2 CONTRACT_VIOLATION cases (right-pad under LEFT_PAD_ONLY, padding under NO_PADDING)

Enforces EXACT expected cause-set equality!
"""

from __future__ import annotations

import time
from collections.abc import Callable
from fractions import Fraction

import numpy as np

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
from stateshear.models import (
    BenchCaseResult,
    BenchSummary,
    CacheOp,
    CacheOpKind,
    LayerKind,
    PaddingContract,
    ShearCause,
    Verdict,
    VerificationReport,
)
from stateshear.semigroup.prover import (
    verify_chunk_vs_step_fp,
    verify_padding_stutter_identity,
    verify_semigroup_associativity_exact,
)

CaseFn = Callable[[], VerificationReport]


def _sim_report(sched: list[CacheOp], cfg: HybridCacheConfig) -> VerificationReport:
    v, c, f, s = simulate_hybrid_schedule(sched, cfg)
    return VerificationReport(
        verdict=v,
        causes=c,
        contract=cfg.padding_contract,
        total_steps_checked=len(sched),
        total_layers_checked=len(cfg.layer_kinds),
        findings=f,
        substates=s,
    )


def _build_cases() -> list[tuple[str, str, Verdict, set[ShearCause], str, CaseFn]]:
    cases: list[tuple[str, str, Verdict, set[ShearCause], str, CaseFn]] = []

    # --- 14 COUNTEREXAMPLE CASES ---

    # 1. Qwen3-Next default recording crop(-1) after 3-token draft -> 3-way shear
    cases.append(
        (
            "SS-C01",
            "horizon",
            Verdict.COUNTEREXAMPLE,
            {
                ShearCause.HYBRID_HORIZON_SHEAR,
                ShearCause.CONV_RECURRENT_INTRA_SHEAR,
                ShearCause.REPORTED_LENGTH_LIE,
            },
            "Qwen3-Next default recording: prefill(3)->chunk(3)->crop(-1) shears recurrent=3 vs KV/Conv/len=5",
            lambda: _sim_report(
                [
                    CacheOp(kind=CacheOpKind.PREFILL, num_tokens=3),
                    CacheOp(kind=CacheOpKind.CHUNK_STEP, num_tokens=3),
                    CacheOp(kind=CacheOpKind.CROP, crop_delta=-1),
                ],
                HybridCacheConfig(recurrent_states_to_keep=0),
            ),
        )
    )

    # 2. Retention k=1 with crop(-2) -> shears recurrent=3 vs KV=4
    cases.append(
        (
            "SS-C02",
            "horizon",
            Verdict.COUNTEREXAMPLE,
            {
                ShearCause.HYBRID_HORIZON_SHEAR,
                ShearCause.CONV_RECURRENT_INTRA_SHEAR,
                ShearCause.REPORTED_LENGTH_LIE,
            },
            "Retention k=1 with crop(-2) shears recurrent=3 while KV/Conv/len=4",
            lambda: _sim_report(
                [
                    CacheOp(kind=CacheOpKind.PREFILL, num_tokens=3),
                    CacheOp(kind=CacheOpKind.CHUNK_STEP, num_tokens=3),
                    CacheOp(kind=CacheOpKind.CROP, crop_delta=-2),
                ],
                HybridCacheConfig(recurrent_states_to_keep=1),
            ),
        )
    )

    # 3. Insufficient rollback history (crop beyond recorded depth)
    cases.append(
        (
            "SS-C03",
            "horizon",
            Verdict.COUNTEREXAMPLE,
            {
                ShearCause.INSUFFICIENT_ROLLBACK_HISTORY,
                ShearCause.HYBRID_HORIZON_SHEAR,
                ShearCause.CONV_RECURRENT_INTRA_SHEAR,
                ShearCause.REPORTED_LENGTH_LIE,
            },
            "crop(-2) after single prefill(4) with k=0 exceeds retained recurrent history",
            lambda: _sim_report(
                [
                    CacheOp(kind=CacheOpKind.PREFILL, num_tokens=4),
                    CacheOp(kind=CacheOpKind.CROP, crop_delta=-2),
                ],
                HybridCacheConfig(recurrent_states_to_keep=0),
            ),
        )
    )

    # 4. Beam reorder_cache + crop(-1) stale recurrent_states_history graft
    cases.append(
        (
            "SS-C04",
            "beam_history",
            Verdict.COUNTEREXAMPLE,
            {ShearCause.BEAM_HISTORY_UNREORDERED},
            "LinearAttentionCacheLayerMixin.reorder_cache([1,0]) + crop(-1) grafts wrong beam recurrent state",
            lambda: _sim_report(
                [
                    CacheOp(kind=CacheOpKind.PREFILL, num_tokens=3),
                    CacheOp(kind=CacheOpKind.DECODE, num_tokens=1),
                    CacheOp(kind=CacheOpKind.REORDER_BEAMS, beam_indices=(1, 0)),
                    CacheOp(kind=CacheOpKind.CROP, crop_delta=-1),
                ],
                HybridCacheConfig(num_beams=2, unreordered_beam_history=True),
            ),
        )
    )

    # 5. Duplicated beam storage alias (beam_indices=[0, 0] shares mutable buffer)
    cases.append(
        (
            "SS-C05",
            "beam_storage",
            Verdict.COUNTEREXAMPLE,
            {ShearCause.BEAM_STORAGE_ALIAS},
            "REORDER_BEAMS([0, 0]) aliases underlying mutable cache storage across sibling beams",
            lambda: _sim_report(
                [
                    CacheOp(kind=CacheOpKind.PREFILL, num_tokens=2),
                    CacheOp(kind=CacheOpKind.REORDER_BEAMS, beam_indices=(0, 0)),
                ],
                HybridCacheConfig(num_beams=2, aliased_beam_storage=True),
            ),
        )
    )

    # 6. Right-padding Conv1d shift-register eviction in schedule
    cases.append(
        (
            "SS-C06",
            "padding",
            Verdict.COUNTEREXAMPLE,
            {ShearCause.PAD_CONV_SHIFT_EVICTION},
            "Right-padding zeros pushed into Conv1d(W=4) shift register during prefill",
            lambda: _sim_report(
                [
                    CacheOp(
                        kind=CacheOpKind.PREFILL,
                        num_tokens=6,
                        attention_mask=(1, 1, 1, 1, 0, 0),
                    )
                ],
                HybridCacheConfig(right_pad_corrupts_conv=True),
            ),
        )
    )

    # 7. Left-padding Conv1d shift-register eviction (illegal even under LEFT_PAD_ONLY!)
    cases.append(
        (
            "SS-C07",
            "padding",
            Verdict.COUNTEREXAMPLE,
            {ShearCause.PAD_CONV_SHIFT_EVICTION},
            "Left-padding zeros pushed into Conv1d window (violates LEFT_PAD_ONLY invariant)",
            lambda: _sim_report(
                [
                    CacheOp(
                        kind=CacheOpKind.PREFILL,
                        num_tokens=4,
                        attention_mask=(0, 0, 1, 1),
                    )
                ],
                HybridCacheConfig(
                    left_pad_corrupts_conv=True,
                    padding_contract=PaddingContract.LEFT_PAD_ONLY,
                ),
            ),
        )
    )

    # 8. Exact rational Fraction semigroup associativity counterexample
    def c08() -> VerificationReport:
        tr = [
            ([[Fraction(1, 2), Fraction(0)], [Fraction(0), Fraction(1)]], [Fraction(1), Fraction(0)]),
            ([[Fraction(1), Fraction(1)], [Fraction(0), Fraction(1, 2)]], [Fraction(0), Fraction(1)]),
        ]
        # Exact answer from [1, 1] is [5/2, 3/2]; supply corrupted [2, 3/2]
        return verify_semigroup_associativity_exact(tr, [Fraction(1), Fraction(1)], [Fraction(2), Fraction(3, 2)])

    cases.append(
        (
            "SS-C08",
            "semigroup",
            Verdict.COUNTEREXAMPLE,
            {ShearCause.SEMIGROUP_ASSOCIATIVITY_DRIFT},
            "Exact rational Fraction affine semigroup composition mismatch",
            c08,
        )
    )

    # 9. Floating-point chunk-vs-step drift far beyond certified FP32 ULP envelope
    def c09() -> VerificationReport:
        a = np.tile(np.eye(4, dtype=np.float64) * 0.9, (6, 1, 1))
        b = np.ones((6, 4), dtype=np.float64) * 0.5
        s0 = np.zeros(4, dtype=np.float64)
        ref = s0.copy()
        for t in range(6):
            ref = a[t] @ ref + b[t]
        return verify_chunk_vs_step_fp(a, b, s0, ref + 0.05, working_dtype="float32")

    cases.append(
        (
            "SS-C09",
            "semigroup",
            Verdict.COUNTEREXAMPLE,
            {ShearCause.SEMIGROUP_ASSOCIATIVITY_DRIFT},
            "Chunked scan deviates 0.05 from step-recurrent (> 8x FP32 ULP envelope)",
            c09,
        )
    )

    # 10. Nonzero dt_bias decay during masked right-padding
    def c10() -> VerificationReport:
        mask = np.array([1, 1, 0], dtype=np.int64)
        rec = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [1.5, 1.5]], dtype=np.float64)
        a_eff = np.array([[[0.9, 0.0], [0.0, 0.9]], [[0.9, 0.0], [0.0, 0.9]], [[0.75, 0.0], [0.0, 0.75]]])
        b_eff = np.array([[1.0, 1.0], [1.1, 1.1], [0.0, 0.0]])
        return verify_padding_stutter_identity(
            mask, recurrent_states=rec, effective_a=a_eff, effective_b=b_eff
        )

    cases.append(
        (
            "SS-C10",
            "padding",
            Verdict.COUNTEREXAMPLE,
            {ShearCause.PAD_NONZERO_DT_DECAY},
            "Masked padding token triggers A_t = 0.75*I != I state decay (Mamba-2 dt_bias bug)",
            c10,
        )
    )

    # 11. Unmasked additive state write B_t != 0 during padding
    def c11() -> VerificationReport:
        mask = np.array([1, 0], dtype=np.int64)
        rec = np.array([[0.0, 0.0], [1.0, 1.0], [1.3, 1.4]], dtype=np.float64)
        a_eff = np.array([[[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]]])
        b_eff = np.array([[1.0, 1.0], [0.3, 0.4]])
        return verify_padding_stutter_identity(
            mask, recurrent_states=rec, effective_a=a_eff, effective_b=b_eff
        )

    cases.append(
        (
            "SS-C11",
            "padding",
            Verdict.COUNTEREXAMPLE,
            {ShearCause.PAD_UNMASKED_STATE_WRITE},
            "Masked padding token performs nonzero B_t write into recurrent state",
            c11,
        )
    )

    # 12. Combined Conv1d shift eviction + nonzero dt decay on same padding step
    def c12() -> VerificationReport:
        mask = np.array([1, 1, 0], dtype=np.int64)
        rec = np.array([[0.0], [1.0], [2.0], [1.6]], dtype=np.float64)
        conv = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 2], [1, 2, 0]], dtype=np.float64)
        a_eff = np.array([[[1.0]], [[1.0]], [[0.8]]])
        b_eff = np.array([[1.0], [1.0], [0.0]])
        return verify_padding_stutter_identity(
            mask, recurrent_states=rec, conv_states=conv, effective_a=a_eff, effective_b=b_eff
        )

    cases.append(
        (
            "SS-C12",
            "padding",
            Verdict.COUNTEREXAMPLE,
            {ShearCause.PAD_CONV_SHIFT_EVICTION, ShearCause.PAD_NONZERO_DT_DECAY},
            "Simultaneous Conv1d right-pad zero shift AND nonzero dt state decay",
            c12,
        )
    )

    # 13. Exact Conv1d(W=4) terminal window trailing-zero eviction
    cases.append(
        (
            "SS-C13",
            "conv_provenance",
            Verdict.COUNTEREXAMPLE,
            {ShearCause.PAD_CONV_SHIFT_EVICTION},
            "Conv1d(W=4) terminal buffer [3, 4, 0] evicted active token 2 via trailing right-pad zero",
            lambda: verify_conv_window_exact(
                np.array([1, 1, 1, 1, 0], dtype=np.int64),
                np.array([3, 4, 0], dtype=np.int64),
                kernel_size=4,
            ),
        )
    )

    # 14. Exact Conv1d(W=4) wrong active suffix / stale beam provenance
    cases.append(
        (
            "SS-C14",
            "conv_provenance",
            Verdict.COUNTEREXAMPLE,
            {ShearCause.CONV_PROVENANCE_MISMATCH},
            "Conv1d(W=4) terminal buffer holds stale [1, 2, 3] instead of expected [2, 3, 4]",
            lambda: verify_conv_window_exact(
                np.array([1, 1, 1, 1], dtype=np.int64),
                np.array([1, 2, 3], dtype=np.int64),
                kernel_size=4,
            ),
        )
    )

    # --- 6 PROVEN / BOUNDED CLEAN CONTROLS (0% FPR) ---

    # 15. Clean full-history rollback + beam reorder + crop
    cases.append(
        (
            "SS-P01",
            "control_proven",
            Verdict.PROVEN,
            set(),
            "Clean hybrid prefill->chunk(3)->reorder([1,0])->crop(-2) with per-token history",
            lambda: _sim_report(
                [
                    CacheOp(kind=CacheOpKind.PREFILL, num_tokens=3),
                    CacheOp(kind=CacheOpKind.CHUNK_STEP, num_tokens=3),
                    CacheOp(kind=CacheOpKind.REORDER_BEAMS, beam_indices=(1, 0)),
                    CacheOp(kind=CacheOpKind.CROP, crop_delta=-2),
                ],
                HybridCacheConfig(num_beams=2, recurrent_states_to_keep=None),
            ),
        )
    )

    # 16. Clean retention k=1 with crop(-1) (matches Codex's passing control!)
    cases.append(
        (
            "SS-P02",
            "control_proven",
            Verdict.PROVEN,
            set(),
            "Qwen3-Next retention k=1 with chunk(3)->crop(-1) (passing control)",
            lambda: _sim_report(
                [
                    CacheOp(kind=CacheOpKind.PREFILL, num_tokens=3),
                    CacheOp(kind=CacheOpKind.CHUNK_STEP, num_tokens=3),
                    CacheOp(kind=CacheOpKind.CROP, crop_delta=-1),
                ],
                HybridCacheConfig(recurrent_states_to_keep=1),
            ),
        )
    )

    # 17. Clean exact rational Fraction semigroup proof
    def c17() -> VerificationReport:
        tr = [
            ([[Fraction(1, 2), Fraction(0)], [Fraction(0), Fraction(1)]], [Fraction(1), Fraction(0)]),
            ([[Fraction(1), Fraction(1)], [Fraction(0), Fraction(1, 2)]], [Fraction(0), Fraction(1)]),
        ]
        return verify_semigroup_associativity_exact(tr, [Fraction(1), Fraction(1)], [Fraction(5, 2), Fraction(3, 2)])

    cases.append(
        (
            "SS-P03",
            "control_proven",
            Verdict.PROVEN,
            set(),
            "Exact rational Fraction affine semigroup composition matches step-by-step",
            c17,
        )
    )

    # 18. Clean FP32 chunk-vs-step within certified ULP envelope
    def c18() -> VerificationReport:
        a = np.tile(np.eye(4, dtype=np.float64) * 0.9, (6, 1, 1))
        b = np.ones((6, 4), dtype=np.float64) * 0.5
        s0 = np.zeros(4, dtype=np.float64)
        ref = s0.copy()
        for t in range(6):
            ref = a[t] @ ref + b[t]
        return verify_chunk_vs_step_fp(a, b, s0, ref + 1e-7, working_dtype="float32")

    cases.append(
        (
            "SS-P04",
            "control_proven",
            Verdict.PROVEN,
            set(),
            "Clean FP32 chunk-vs-step within certified Higham forward ULP envelope",
            c18,
        )
    )

    # 19. Clean exact Conv1d(W=4) + BF16 CRC-16 sentinel roundtrip (survives python -O!)
    def c19() -> VerificationReport:
        tag = ConvTag(beam_id=3, active_pos=1024)
        vec = encode_conv_sentinel_bf16(tag, dim=64, amplitude=8.0)
        decoded = decode_conv_sentinel_bf16(vec)
        if decoded != tag:
            return VerificationReport(
                verdict=Verdict.COUNTEREXAMPLE,
                causes=[ShearCause.CONV_PROVENANCE_MISMATCH],
                summary=f"BF16 CRC-16 sentinel decode mismatch: {decoded!r} != {tag!r}",
            )
        return verify_conv_window_exact(
            np.array([0, 0, 1, 1, 1, 1, 0], dtype=np.int64),
            np.array([2, 3, 4], dtype=np.int64),
            kernel_size=4,
        )

    cases.append(
        (
            "SS-P05",
            "control_proven",
            Verdict.PROVEN,
            set(),
            "Exact Conv1d(W=4) active suffix [2,3,4] + BF16 CRC-16 sentinel roundtrip",
            c19,
        )
    )

    # 20. Exhaustive bounded sweep across all rollback schedules up to 4 added tokens -> BOUNDED
    def c20() -> VerificationReport:
        sw = enumerate_rollback_schedules(
            prefix_len=2,
            max_added_tokens=4,
            config=HybridCacheConfig(
                layer_kinds=(LayerKind.LINEAR_RECURRENT, LayerKind.FULL_ATTENTION),
                recurrent_states_to_keep=None,
            ),
        )
        return VerificationReport(
            verdict=sw.verdict,
            causes=sw.causes,
            total_steps_checked=sw.total_schedules,
        )

    cases.append(
        (
            "SS-P06",
            "control_bounded",
            Verdict.BOUNDED,
            set(),
            "Exhaustive bounded sweep over all rollback partitions (<= 4 added tokens) -> BOUNDED",
            c20,
        )
    )

    # --- 4 HONEST EPISTEMIC UNKNOWN CASES ---

    # 21. Nonlinear RNN transition -> UNKNOWN
    cases.append(
        (
            "SS-K01",
            "epistemic_unknown",
            Verdict.UNKNOWN,
            {ShearCause.NONLINEAR_TRANSITION_UNMODELED},
            "Nonlinear LSTM/GRU transition abstains honestly with UNKNOWN",
            lambda: verify_chunk_vs_step_fp(
                np.ones((2, 2, 2)),
                np.zeros((2, 2)),
                np.zeros(2),
                np.zeros(2),
                is_linear_affine=False,
            ),
        )
    )

    # 22. Residual inside ULP precision grey zone (independent explicit FP32 perturbation!) -> UNKNOWN
    def c22() -> VerificationReport:
        a = np.tile(np.eye(2, dtype=np.float64) * 0.5, (2, 1, 1))
        b = np.ones((2, 2), dtype=np.float64)
        s0 = np.zeros(2, dtype=np.float64)
        # Exact analytical final state: S_1 = [1, 1], S_2 = 0.5*[1, 1] + [1, 1] = [1.5, 1.5]
        # Per-coordinate FP32 envelope at T=2 is ~6.56e-7; an explicit 2.0e-6 perturbation sits cleanly in (env, 8*env]!
        exact_s2 = np.array([1.5, 1.5], dtype=np.float64)
        return verify_chunk_vs_step_fp(a, b, s0, exact_s2 + 2.0e-6, working_dtype="float32")

    cases.append(
        (
            "SS-K02",
            "epistemic_unknown",
            Verdict.UNKNOWN,
            {ShearCause.ULP_PRECISION_GREY_ZONE},
            "Residual at 3x FP32 ULP envelope abstains honestly with UNKNOWN (grey zone)",
            c22,
        )
    )

    # 23. Empty schedule -> UNKNOWN
    cases.append(
        (
            "SS-K03",
            "epistemic_unknown",
            Verdict.UNKNOWN,
            {ShearCause.EMPTY_SCHEDULE},
            "Empty operation schedule abstains with UNKNOWN (never vacuous PROVEN)",
            lambda: _sim_report([], HybridCacheConfig()),
        )
    )

    # 24. Empty exact semigroup transition list -> UNKNOWN
    cases.append(
        (
            "SS-K04",
            "epistemic_unknown",
            Verdict.UNKNOWN,
            {ShearCause.EMPTY_SCHEDULE},
            "Empty exact semigroup transition list abstains with UNKNOWN",
            lambda: verify_semigroup_associativity_exact([], [Fraction(0)], [Fraction(0)]),
        )
    )

    # --- 2 EXPLICIT CONTRACT_VIOLATION CASES ---

    # 25. Right-padding passed to LEFT_PAD_ONLY generation contract
    cases.append(
        (
            "SS-V01",
            "contract_violation",
            Verdict.CONTRACT_VIOLATION,
            {ShearCause.PADDING_CONTRACT_VIOLATION},
            "Right-padding supplied under LEFT_PAD_ONLY generation contract -> CONTRACT_VIOLATION",
            lambda: verify_padding_stutter_identity(
                np.array([1, 1, 0], dtype=np.int64),
                recurrent_states=np.zeros((4, 2)),
                contract=PaddingContract.LEFT_PAD_ONLY,
            ),
        )
    )

    # 26. Left-padding passed to NO_PADDING contract
    cases.append(
        (
            "SS-V02",
            "contract_violation",
            Verdict.CONTRACT_VIOLATION,
            {ShearCause.PADDING_CONTRACT_VIOLATION},
            "Left-padding supplied under NO_PADDING contract -> CONTRACT_VIOLATION",
            lambda: verify_padding_stutter_identity(
                np.array([0, 1, 1], dtype=np.int64),
                recurrent_states=np.zeros((4, 2)),
                contract=PaddingContract.NO_PADDING,
            ),
        )
    )

    return cases


def run_benchmark() -> BenchSummary:
    """Execute all 26 StateShearBench cases with exact cause-set equality."""
    cases = _build_cases()
    results: list[BenchCaseResult] = []
    t_total0 = time.perf_counter()

    tp = fp = fn = tn = unk_exp = unk_match = con_exp = con_match = 0

    for case_id, category, exp_verdict, exp_causes, desc, fn_call in cases:
        t0 = time.perf_counter()
        try:
            report = fn_call()
            obs_verdict = report.verdict
            obs_causes = list(report.causes)
            err_note = ""
        except Exception as exc:
            obs_verdict = Verdict.UNKNOWN
            obs_causes = []
            err_note = f" [EXCEPTION: {type(exc).__name__}: {exc}]"
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        passed = (not err_note) and obs_verdict == exp_verdict and set(obs_causes) == exp_causes

        if exp_verdict == Verdict.COUNTEREXAMPLE:
            if passed:
                tp += 1
            else:
                fn += 1
        elif exp_verdict in (Verdict.PROVEN, Verdict.BOUNDED):
            if passed:
                tn += 1
            else:
                fp += 1
        elif exp_verdict == Verdict.UNKNOWN:
            unk_exp += 1
            if passed:
                unk_match += 1
        elif exp_verdict == Verdict.CONTRACT_VIOLATION:
            con_exp += 1
            if passed:
                con_match += 1

        results.append(
            BenchCaseResult(
                case_id=case_id,
                category=category,
                expected_verdict=exp_verdict,
                observed_verdict=obs_verdict,
                expected_causes=sorted(exp_causes, key=lambda c: c.value),
                observed_causes=obs_causes,
                passed=passed,
                elapsed_ms=round(elapsed_ms, 3),
                description=desc + err_note,
            )
        )

    total_ms = (time.perf_counter() - t_total0) * 1000.0
    passed_count = sum(1 for r in results if r.passed)
    return BenchSummary(
        total_cases=len(results),
        passed_cases=passed_count,
        failed_cases=len(results) - passed_count,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        true_negatives=tn,
        unknown_expected=unk_exp,
        unknown_matched=unk_match,
        contract_expected=con_exp,
        contract_matched=con_match,
        total_elapsed_ms=round(total_ms, 2),
        results=results,
    )
