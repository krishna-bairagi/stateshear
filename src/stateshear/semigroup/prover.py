"""Engine 2: Affine Semigroup Associativity & Exact 0-ULP Mask-Zero Stutter Verifier.

Provides THREE complementary mathematical guarantees:
  1. **Exact Rational Semigroup Prover (`verify_semigroup_associativity_exact`)**:
     Uses Python `fractions.Fraction` exact arithmetic to verify associativity of affine
     recurrence operators `T_t(S) = A_t @ S + b_t` (covering Mamba-2, Gated-DeltaNet,
     RWKV, GLA, RetNet) across arbitrary chunk splits with ZERO rounding noise.
  2. **Componentwise Higham ULP-Bounded FP32/FP16/BF16 Verifier (`verify_chunk_vs_step_fp`)**:
     Propagates per-coordinate forward rounding bounds `e_t = |A_t| e_{t-1} + gamma_nnz *
     (|A_t| |s_{t-1}| + |b_t|)` using true IEEE-754 unit roundoff (`u = 2^-53, 2^-24, 2^-11,
     2^-8`) and row non-zero counts (`nnz`), with explicit overflow, underflow, and vacuity
     checks:
       - Non-finite / overflow / underflow / vacuous envelope -> honest `UNKNOWN`
       - Non-affine transition -> honest `UNKNOWN (NONLINEAR_TRANSITION_UNMODELED)`
       - Componentwise residual <= tight envelope -> `PROVEN`
       - Componentwise residual in `(envelope, grey_zone_multiplier * envelope]` -> `UNKNOWN`
       - Componentwise residual > `grey_zone_multiplier * envelope` -> `COUNTEREXAMPLE`
  3. **Exact 0-ULP Mask-Zero Stutter Identity (`verify_padding_stutter_identity`)**:
     For every padding token (`m_t = 0`), enforces exact freeze (`S_t == S_{t-1}`, `C_t == C_{t-1}`,
     plus operator check `A_t == I`, `B_t == 0` when supplied) and diagnoses the 3 physical
     failure mechanisms (`PAD_CONV_SHIFT_EVICTION`, `PAD_NONZERO_DT_DECAY`,
     `PAD_UNMASKED_STATE_WRITE`) respecting `PaddingContract`.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from itertools import pairwise
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from stateshear.models import (
    PaddingContract,
    ShearCause,
    ShearFinding,
    Verdict,
    VerificationReport,
)

# True IEEE-754 unit roundoff u = eps / 2 and minimum positive normal for underflow detection
_UNIT_ROUNDOFF: dict[str, float] = {
    "float64": 2.0**-53,
    "float32": 2.0**-24,
    "float16": 2.0**-11,
    "bfloat16": 2.0**-8,
}

_MIN_NORMAL: dict[str, float] = {
    "float64": 2.0**-1022,
    "float32": 2.0**-126,
    "float16": 2.0**-14,
    "bfloat16": 2.0**-126,
}


def _to_exact_fraction(value: int | Fraction, *, label: str) -> Fraction:
    """Strictly convert int or Fraction to Fraction (rejects bool and float)."""
    if isinstance(value, bool):
        raise TypeError(f"{label} must be int or Fraction, not bool")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    raise TypeError(
        f"{label} must be exact int or Fraction (got {type(value).__name__}); "
        "floats are rejected to avoid silent binary-rounding drift."
    )


def _validate_exact_affine(
    a_mat: Sequence[Sequence[int | Fraction]],
    b_vec: Sequence[int | Fraction],
    *,
    dim: int,
    label: str,
) -> tuple[list[list[Fraction]], list[Fraction]]:
    if len(a_mat) != dim:
        raise ValueError(f"{label}: A has {len(a_mat)} rows, expected {dim}")
    if len(b_vec) != dim:
        raise ValueError(f"{label}: b has length {len(b_vec)}, expected {dim}")
    a_frac: list[list[Fraction]] = []
    for r_idx, row in enumerate(a_mat):
        if len(row) != dim:
            raise ValueError(f"{label}: A row {r_idx} has length {len(row)}, expected {dim}")
        a_frac.append(
            [_to_exact_fraction(v, label=f"{label}.A[{r_idx},{c}]") for c, v in enumerate(row)]
        )
    b_frac = [_to_exact_fraction(v, label=f"{label}.b[{i}]") for i, v in enumerate(b_vec)]
    return a_frac, b_frac


def _compose_pair_exact(
    left: tuple[list[list[Fraction]], list[Fraction]],
    right: tuple[list[list[Fraction]], list[Fraction]],
) -> tuple[list[list[Fraction]], list[Fraction]]:
    a1, b1 = left
    a2, b2 = right
    dim = len(b1)
    a_out: list[list[Fraction]] = [
        [sum((a2[i][k] * a1[k][j] for k in range(dim)), Fraction(0)) for j in range(dim)]
        for i in range(dim)
    ]
    b_out: list[Fraction] = [
        sum((a2[i][k] * b1[k] for k in range(dim)), Fraction(0)) + b2[i] for i in range(dim)
    ]
    return a_out, b_out


def compose_affine_exact(
    transitions: Sequence[tuple[Sequence[Sequence[int | Fraction]], Sequence[int | Fraction]]],
) -> tuple[list[list[Fraction]], list[Fraction]]:
    """Compose a non-empty sequence of exact rational affine maps `T_{N-1} o ... o T_0`."""
    if not transitions:
        raise ValueError("transitions must be non-empty")
    dim = len(transitions[0][1])
    if dim == 0:
        raise ValueError("Affine state dimension must be >= 1")
    exact_ops = [
        _validate_exact_affine(a, b, dim=dim, label=f"transitions[{idx}]")
        for idx, (a, b) in enumerate(transitions)
    ]
    cur = exact_ops[0]
    for op in exact_ops[1:]:
        cur = _compose_pair_exact(cur, op)
    return cur


def apply_affine_exact(
    op: tuple[Sequence[Sequence[int | Fraction]], Sequence[int | Fraction]],
    state: Sequence[int | Fraction],
) -> list[Fraction]:
    """Apply an exact rational affine map `(A, b)` to `state` (`A @ state + b`)."""
    dim = len(state)
    if dim == 0:
        raise ValueError("State dimension must be >= 1")
    s_frac = [_to_exact_fraction(v, label=f"state[{i}]") for i, v in enumerate(state)]
    a_mat, b_vec = _validate_exact_affine(op[0], op[1], dim=dim, label="op")
    return [
        sum((a_mat[i][j] * s_frac[j] for j in range(dim)), Fraction(0)) + b_vec[i]
        for i in range(dim)
    ]


def verify_semigroup_associativity_exact(
    transitions: Sequence[tuple[Sequence[Sequence[int | Fraction]], Sequence[int | Fraction]]],
    s0: Sequence[int | Fraction],
    observed_final_state: Sequence[int | Fraction] | None = None,
    *,
    chunk_splits: Sequence[int] | None = None,
) -> VerificationReport:
    """Exact rational verification of chunked parallel scan vs sequential step recurrence."""
    if not transitions:
        return VerificationReport(
            verdict=Verdict.UNKNOWN,
            causes=[ShearCause.EMPTY_SCHEDULE],
            summary="UNKNOWN: empty transition list cannot be verified.",
        )

    dim = len(s0)
    if dim == 0:
        raise ValueError("Initial state s0 must have dimension >= 1")
    s0_frac = [_to_exact_fraction(v, label=f"s0[{i}]") for i, v in enumerate(s0)]

    n_steps = len(transitions)
    exact_ops: list[tuple[list[list[Fraction]], list[Fraction]]] = [
        _validate_exact_affine(a, b, dim=dim, label=f"transitions[{idx}]")
        for idx, (a, b) in enumerate(transitions)
    ]

    # 1. Exact sequential scan
    s_seq = list(s0_frac)
    for op in exact_ops:
        s_seq = apply_affine_exact(op, s_seq)

    # 2. Exact chunked semigroup scan across requested split points
    splits = sorted(set(chunk_splits)) if chunk_splits is not None else [n_steps // 2]
    for sp in splits:
        if sp < 0 or sp > n_steps:
            raise ValueError(f"chunk_split {sp} out of valid range [0, {n_steps}]")
    boundaries = [0, *[sp for sp in splits if 0 < sp < n_steps], n_steps]

    chunk_maps: list[tuple[list[list[Fraction]], list[Fraction]]] = []
    for start, end in pairwise(boundaries):
        cur = exact_ops[start]
        for op in exact_ops[start + 1 : end]:
            cur = _compose_pair_exact(cur, op)
        chunk_maps.append(cur)

    s_chunk = list(s0_frac)
    for cm in chunk_maps:
        s_chunk = apply_affine_exact(cm, s_chunk)

    if s_chunk != s_seq:
        raise RuntimeError(
            f"Internal exact affine semigroup invariant broken: chunk={s_chunk} != seq={s_seq}"
        )

    if observed_final_state is not None:
        if len(observed_final_state) != dim:
            raise ValueError(
                f"observed_final_state length ({len(observed_final_state)}) != dim ({dim})"
            )
        obs = [
            _to_exact_fraction(v, label=f"observed_final_state[{i}]")
            for i, v in enumerate(observed_final_state)
        ]
        if obs != s_seq:
            max_diff = max(abs(o - r) for o, r in zip(obs, s_seq, strict=True))
            return VerificationReport(
                verdict=Verdict.COUNTEREXAMPLE,
                causes=[ShearCause.SEMIGROUP_ASSOCIATIVITY_DRIFT],
                total_steps_checked=n_steps,
                total_layers_checked=1,
                findings=[
                    ShearFinding(
                        step_idx=n_steps - 1,
                        layer_idx=0,
                        beam_idx=0,
                        cause=ShearCause.SEMIGROUP_ASSOCIATIVITY_DRIFT,
                        expected=str([str(x) for x in s_seq]),
                        observed=str([str(x) for x in obs]),
                        detail=f"Exact rational semigroup mismatch (max_diff={float(max_diff):.6e}).",
                    )
                ],
                metadata={"exact_max_diff": float(max_diff), "dim": dim},
                summary=f"COUNTEREXAMPLE: exact rational chunk-vs-step divergence ({float(max_diff):.3e}).",
            )

    return VerificationReport(
        verdict=Verdict.PROVEN,
        causes=[],
        total_steps_checked=n_steps,
        total_layers_checked=1,
        metadata={"dim": dim, "chunks": len(chunk_maps)},
        summary=f"PROVEN: exact rational affine semigroup associativity holds across {n_steps} steps ({len(chunk_maps)} chunks).",
    )


def verify_chunk_vs_step_fp(
    a_seq: NDArray[Any],
    b_seq: NDArray[Any],
    s0: NDArray[Any],
    observed_chunk_state: NDArray[Any],
    *,
    working_dtype: Literal["float64", "float32", "float16", "bfloat16"] = "float32",
    is_linear_affine: bool = True,
    grey_zone_multiplier: float = 8.0,
) -> VerificationReport:
    """Componentwise Higham ULP-bounded chunk-vs-step verifier for FP32/FP16/BF16 scans.

    Uses true unit roundoff `u` and actual per-row non-zero counts (`nnz`) to propagate
    componentwise forward rounding bounds `e_t = |A_t| e_{t-1} + gamma_nnz (|A_t| |s_{t-1}| + |b_t|)`.
    Abstains honestly (`UNKNOWN`) on non-affine recurrences, empty sequences, overflow,
    underflow, vacuous envelopes, or grey-zone residuals.
    """
    if not is_linear_affine:
        return VerificationReport(
            verdict=Verdict.UNKNOWN,
            causes=[ShearCause.NONLINEAR_TRANSITION_UNMODELED],
            summary="UNKNOWN: nonlinear transition cannot be verified by the affine semigroup prover.",
        )

    if working_dtype not in _UNIT_ROUNDOFF:
        raise ValueError(f"Unsupported working_dtype {working_dtype!r}")
    if not np.isfinite(grey_zone_multiplier) or grey_zone_multiplier < 1.0:
        raise ValueError(f"grey_zone_multiplier must be finite and >= 1.0, got {grey_zone_multiplier}")

    a_raw = np.asarray(a_seq)
    b_raw = np.asarray(b_seq)
    s0_raw = np.asarray(s0)
    obs_raw = np.asarray(observed_chunk_state)
    for name, arr in (
        ("a_seq", a_raw),
        ("b_seq", b_raw),
        ("s0", s0_raw),
        ("observed_chunk_state", obs_raw),
    ):
        if np.iscomplexobj(arr) or np.issubdtype(arr.dtype, np.bool_):
            raise ValueError(f"{name} must be a real numeric array, got dtype={arr.dtype}")

    a = a_raw.astype(np.float64, copy=False)
    b = b_raw.astype(np.float64, copy=False)
    s_init = s0_raw.astype(np.float64, copy=False)
    obs = obs_raw.astype(np.float64, copy=False)

    if a.ndim != 3 or b.ndim != 2 or s_init.ndim != 1 or obs.ndim != 1:
        raise ValueError(
            "Expected shapes a_seq=(T,D,D), b_seq=(T,D), s0=(D,), observed_chunk_state=(D,)"
        )
    t_steps, d1, d2 = a.shape
    if d1 != d2 or d1 == 0 or b.shape != (t_steps, d1) or s_init.shape != (d1,) or obs.shape != (d1,):
        raise ValueError("Incompatible shapes in verify_chunk_vs_step_fp")

    if t_steps == 0:
        return VerificationReport(
            verdict=Verdict.UNKNOWN,
            causes=[ShearCause.EMPTY_SCHEDULE],
            summary="UNKNOWN: empty transition sequence (T=0) cannot be verified.",
        )

    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and np.all(np.isfinite(s_init))):
        return VerificationReport(
            verdict=Verdict.UNKNOWN,
            causes=[ShearCause.ULP_PRECISION_GREY_ZONE],
            total_steps_checked=t_steps,
            total_layers_checked=1,
            summary="UNKNOWN: non-finite inputs in affine transition sequence.",
        )

    if not np.all(np.isfinite(obs)):
        return VerificationReport(
            verdict=Verdict.COUNTEREXAMPLE,
            causes=[ShearCause.SEMIGROUP_ASSOCIATIVITY_DRIFT],
            total_steps_checked=t_steps,
            total_layers_checked=1,
            findings=[
                ShearFinding(
                    step_idx=t_steps - 1,
                    layer_idx=0,
                    beam_idx=0,
                    cause=ShearCause.SEMIGROUP_ASSOCIATIVITY_DRIFT,
                    expected="finite final state",
                    observed="NaN/Inf in observed_chunk_state",
                    detail="Observed chunked scan state contains non-finite values while inputs are finite.",
                )
            ],
            summary="COUNTEREXAMPLE: observed chunked state contains NaN/Inf.",
        )

    u = _UNIT_ROUNDOFF[working_dtype]
    min_normal = _MIN_NORMAL[working_dtype]

    s_cur = s_init.copy()
    e_cur = np.zeros(d1, dtype=np.float64)
    underflow_risk = False
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        for t in range(t_steps):
            at = a[t]
            bt = b[t]
            abs_at = np.abs(at)
            nz_a = abs_at[abs_at > 0.0]
            if nz_a.size > 0 and float(np.min(nz_a)) < min_normal * 4.0:
                underflow_risk = True

            s_next = at @ s_cur + bt
            nz_s = np.abs(s_next)[np.abs(s_next) > 0.0]
            if nz_s.size > 0 and float(np.min(nz_s)) < min_normal * 4.0:
                underflow_risk = True

            # Effective dot-product length per row = non-zero count in A_t[i] + (1 if b_t[i] != 0)
            row_nnz = np.count_nonzero(at, axis=1).astype(np.float64) + (bt != 0.0).astype(np.float64)
            eff_n = np.maximum(row_nnz, 0.0)
            denom = 1.0 - eff_n * u
            if np.any(denom <= 0.0):
                return VerificationReport(
                    verdict=Verdict.UNKNOWN,
                    causes=[ShearCause.ULP_PRECISION_GREY_ZONE],
                    total_steps_checked=t_steps,
                    total_layers_checked=1,
                    metadata={"working_dtype": working_dtype, "step": t},
                    summary=f"UNKNOWN: Higham gamma_n denominator non-positive at step {t} for {working_dtype}.",
                )
            gamma_vec = (eff_n * u) / denom
            local_abs = abs_at @ np.abs(s_cur) + np.abs(bt)
            e_next = abs_at @ e_cur + gamma_vec * local_abs

            if not (np.all(np.isfinite(s_next)) and np.all(np.isfinite(e_next))):
                return VerificationReport(
                    verdict=Verdict.UNKNOWN,
                    causes=[ShearCause.ULP_PRECISION_GREY_ZONE],
                    total_steps_checked=t + 1,
                    total_layers_checked=1,
                    metadata={"working_dtype": working_dtype, "overflow_step": t},
                    summary=f"UNKNOWN: reference state or rounding envelope overflowed at step {t}.",
                )
            s_cur = s_next
            e_cur = e_next

        if working_dtype in ("float16", "bfloat16") and t_steps >= 2:
            step_norms = np.array([float(np.linalg.norm(a[t], ord=np.inf)) for t in range(t_steps)])
            nz_norms = step_norms[step_norms > 0.0]
            if nz_norms.size >= 2 and float(np.min(nz_norms)) ** 2 < min_normal * 4.0:
                underflow_risk = True

        diff_vec = np.abs(obs - s_cur)
        if not np.all(np.isfinite(diff_vec)):
            return VerificationReport(
                verdict=Verdict.UNKNOWN,
                causes=[ShearCause.ULP_PRECISION_GREY_ZONE],
                total_steps_checked=t_steps,
                total_layers_checked=1,
                summary="UNKNOWN: residual computation overflowed float64.",
            )

        envelope_vec = 2.0 * e_cur
        scale_vec = np.maximum(np.abs(s_cur), 1.0)
        vacuous_mask = (envelope_vec > 0.0) & (envelope_vec >= 0.5 * scale_vec)

        residual_linf = float(np.max(diff_vec))
        max_envelope = float(np.max(envelope_vec))

    if underflow_risk:
        return VerificationReport(
            verdict=Verdict.UNKNOWN,
            causes=[ShearCause.ULP_PRECISION_GREY_ZONE],
            total_steps_checked=t_steps,
            total_layers_checked=1,
            metadata={
                "working_dtype": working_dtype,
                "residual_linf": residual_linf,
                "certified_envelope": max_envelope,
                "max_envelope": max_envelope,
                "underflow_risk": True,
            },
            summary=(
                f"UNKNOWN: intermediate values approach {working_dtype} subnormal/underflow regime; "
                f"abstaining rather than issuing an unsound verdict (residual={residual_linf:.3e})."
            ),
        )

    ce_mask = (~vacuous_mask) & (diff_vec > grey_zone_multiplier * envelope_vec)
    if np.any(ce_mask):
        worst_idx = int(np.argmax(np.where(ce_mask, diff_vec, -1.0)))
        return VerificationReport(
            verdict=Verdict.COUNTEREXAMPLE,
            causes=[ShearCause.SEMIGROUP_ASSOCIATIVITY_DRIFT],
            total_steps_checked=t_steps,
            total_layers_checked=1,
            findings=[
                ShearFinding(
                    step_idx=t_steps - 1,
                    layer_idx=0,
                    beam_idx=0,
                    cause=ShearCause.SEMIGROUP_ASSOCIATIVITY_DRIFT,
                    expected=f"coord[{worst_idx}] residual <= {grey_zone_multiplier * envelope_vec[worst_idx]:.3e} ({working_dtype})",
                    observed=f"coord[{worst_idx}] residual = {diff_vec[worst_idx]:.3e} (envelope={envelope_vec[worst_idx]:.3e})",
                    detail=(
                        f"Chunked scan diverged at coordinate {worst_idx} beyond {grey_zone_multiplier}x "
                        f"componentwise {working_dtype} rounding bound (max_residual={residual_linf:.3e})."
                    ),
                )
            ],
            metadata={
                "working_dtype": working_dtype,
                "residual_linf": residual_linf,
                "certified_envelope": max_envelope,
                "max_envelope": max_envelope,
                "worst_coord": worst_idx,
            },
            summary=(
                f"COUNTEREXAMPLE: coord {worst_idx} residual {diff_vec[worst_idx]:.3e} exceeds "
                f"{grey_zone_multiplier}x {working_dtype} bound ({envelope_vec[worst_idx]:.3e})."
            ),
        )

    if np.any(vacuous_mask):
        return VerificationReport(
            verdict=Verdict.UNKNOWN,
            causes=[ShearCause.ULP_PRECISION_GREY_ZONE],
            total_steps_checked=t_steps,
            total_layers_checked=1,
            metadata={
                "working_dtype": working_dtype,
                "residual_linf": residual_linf,
                "certified_envelope": max_envelope,
                "max_envelope": max_envelope,
                "vacuous_envelope": True,
            },
            summary=(
                f"UNKNOWN: {working_dtype} rounding envelope grew vacuous (>= 50% of state scale; "
                f"max_envelope={max_envelope:.3e}, residual={residual_linf:.3e})."
            ),
        )

    grey_mask = diff_vec > envelope_vec
    if np.any(grey_mask):
        worst_idx = int(np.argmax(np.where(grey_mask, diff_vec, -1.0)))
        return VerificationReport(
            verdict=Verdict.UNKNOWN,
            causes=[ShearCause.ULP_PRECISION_GREY_ZONE],
            total_steps_checked=t_steps,
            total_layers_checked=1,
            metadata={
                "working_dtype": working_dtype,
                "residual_linf": residual_linf,
                "certified_envelope": max_envelope,
                "max_envelope": max_envelope,
                "worst_coord": worst_idx,
            },
            summary=(
                f"UNKNOWN: coord {worst_idx} residual {diff_vec[worst_idx]:.3e} lies in "
                f"({envelope_vec[worst_idx]:.3e}, {grey_zone_multiplier * envelope_vec[worst_idx]:.3e}] "
                f"ULP grey zone for {working_dtype}."
            ),
        )

    return VerificationReport(
        verdict=Verdict.PROVEN,
        causes=[],
        total_steps_checked=t_steps,
        total_layers_checked=1,
        metadata={
            "working_dtype": working_dtype,
            "residual_linf": residual_linf,
            "certified_envelope": max_envelope,
            "max_envelope": max_envelope,
        },
        summary=(
            f"PROVEN: every coordinate within componentwise {working_dtype} rounding bound "
            f"(max_residual={residual_linf:.3e} <= max_envelope={max_envelope:.3e})."
        ),
    )


def verify_padding_stutter_identity(
    attention_mask: NDArray[Any],
    *,
    recurrent_states: NDArray[Any],
    conv_states: NDArray[Any] | None = None,
    effective_a: NDArray[Any] | None = None,
    effective_b: NDArray[Any] | None = None,
    contract: PaddingContract = PaddingContract.ARBITRARY_MASK,
) -> VerificationReport:
    """Exact 0-ULP Mask-Zero Stutter Identity verifier with 3-way physical diagnosis."""
    mask = np.asarray(attention_mask)
    if mask.ndim != 1 or not (np.issubdtype(mask.dtype, np.integer) or np.issubdtype(mask.dtype, np.bool_)):
        raise ValueError("attention_mask must be a 1D integer or bool array of {0, 1}")
    mask_list = [int(x) for x in mask.tolist()]
    if any(x not in (0, 1) for x in mask_list):
        raise ValueError("attention_mask must contain only 0 and 1")

    t_steps = len(mask_list)
    if t_steps == 0:
        return VerificationReport(
            verdict=Verdict.UNKNOWN,
            causes=[ShearCause.EMPTY_SCHEDULE],
            contract=contract,
            summary="UNKNOWN: empty attention_mask (T=0).",
        )

    rec = np.asarray(recurrent_states)
    if np.issubdtype(rec.dtype, np.bool_) or np.iscomplexobj(rec):
        raise ValueError(f"recurrent_states must be a real numeric array, got dtype={rec.dtype}")
    if rec.shape[0] != t_steps + 1:
        raise ValueError(
            f"recurrent_states leading dim ({rec.shape[0]}) must equal T + 1 ({t_steps + 1})"
        )

    conv: NDArray[Any] | None = None
    if conv_states is not None:
        conv = np.asarray(conv_states)
        if np.issubdtype(conv.dtype, np.bool_) or np.iscomplexobj(conv):
            raise ValueError(f"conv_states must be a real numeric array, got dtype={conv.dtype}")
        if conv.shape[0] != t_steps + 1:
            raise ValueError(
                f"conv_states leading dim ({conv.shape[0]}) must equal T + 1 ({t_steps + 1})"
            )

    eff_a: NDArray[Any] | None = None
    if effective_a is not None:
        eff_a = np.asarray(effective_a)
        if eff_a.shape[0] != t_steps:
            raise ValueError(f"effective_a leading dim ({eff_a.shape[0]}) must equal T ({t_steps})")

    eff_b: NDArray[Any] | None = None
    if effective_b is not None:
        eff_b = np.asarray(effective_b)
        if eff_b.shape[0] != t_steps:
            raise ValueError(f"effective_b leading dim ({eff_b.shape[0]}) must equal T ({t_steps})")

    has_zero = 0 in mask_list
    if contract == PaddingContract.NO_PADDING and has_zero:
        first_zero = mask_list.index(0)
        return VerificationReport(
            verdict=Verdict.CONTRACT_VIOLATION,
            causes=[ShearCause.PADDING_CONTRACT_VIOLATION],
            contract=contract,
            total_steps_checked=t_steps,
            total_layers_checked=1,
            findings=[
                ShearFinding(
                    step_idx=first_zero,
                    layer_idx=0,
                    beam_idx=0,
                    cause=ShearCause.PADDING_CONTRACT_VIOLATION,
                    expected="no padding tokens under NO_PADDING contract",
                    observed=f"attention_mask[{first_zero}] == 0",
                    detail="Caller supplied padding tokens under a NO_PADDING contract.",
                )
            ],
            summary="CONTRACT_VIOLATION: padding tokens passed under NO_PADDING contract.",
        )

    if contract == PaddingContract.LEFT_PAD_ONLY and has_zero:
        if all(v == 0 for v in mask_list):
            bad_idx = 0
        else:
            first_one = mask_list.index(1)
            bad_idx = next((i for i in range(first_one, t_steps) if mask_list[i] == 0), -1)
        if bad_idx >= 0:
            return VerificationReport(
                verdict=Verdict.CONTRACT_VIOLATION,
                causes=[ShearCause.PADDING_CONTRACT_VIOLATION],
                contract=contract,
                total_steps_checked=t_steps,
                total_layers_checked=1,
                findings=[
                    ShearFinding(
                        step_idx=bad_idx,
                        layer_idx=0,
                        beam_idx=0,
                        cause=ShearCause.PADDING_CONTRACT_VIOLATION,
                        expected="left-padding only (all zeros precede all ones)",
                        observed=f"non-left zero at step {bad_idx} in mask {mask_list}",
                        detail="Caller supplied right/interior/all-zero padding under LEFT_PAD_ONLY contract.",
                    )
                ],
                summary=f"CONTRACT_VIOLATION: non-left padding at step {bad_idx} under LEFT_PAD_ONLY contract.",
            )

    findings: list[ShearFinding] = []
    causes: set[ShearCause] = set()
    padded_steps = 0

    for t in range(t_steps):
        if mask_list[t] != 0:
            continue
        padded_steps += 1
        s_prev = rec[t]
        s_cur = rec[t + 1]

        if not (np.all(np.isfinite(s_prev)) and np.all(np.isfinite(s_cur))):
            causes.add(ShearCause.PAD_UNMASKED_STATE_WRITE)
            findings.append(
                ShearFinding(
                    step_idx=t,
                    layer_idx=0,
                    beam_idx=0,
                    cause=ShearCause.PAD_UNMASKED_STATE_WRITE,
                    expected="finite frozen recurrent state on m_t=0",
                    observed="NaN/Inf in recurrent state",
                    detail=f"Step {t} (m_t=0): non-finite recurrent state detected.",
                )
            )
            continue

        if conv is not None:
            c_prev = conv[t]
            c_cur = conv[t + 1]
            if not (np.all(np.isfinite(c_prev)) and np.all(np.isfinite(c_cur))):
                causes.add(ShearCause.PAD_CONV_SHIFT_EVICTION)
                findings.append(
                    ShearFinding(
                        step_idx=t,
                        layer_idx=0,
                        beam_idx=0,
                        cause=ShearCause.PAD_CONV_SHIFT_EVICTION,
                        expected="finite frozen conv_state on m_t=0",
                        observed="NaN/Inf in conv_state",
                        detail=f"Step {t} (m_t=0): non-finite Conv1d state detected.",
                    )
                )
            elif not np.array_equal(c_prev, c_cur):
                c_diff = float(np.max(np.abs(c_cur.astype(np.float64) - c_prev.astype(np.float64))))
                causes.add(ShearCause.PAD_CONV_SHIFT_EVICTION)
                findings.append(
                    ShearFinding(
                        step_idx=t,
                        layer_idx=0,
                        beam_idx=0,
                        cause=ShearCause.PAD_CONV_SHIFT_EVICTION,
                        expected="C_t == C_{t-1} (exact 0-ULP freeze on m_t=0)",
                        observed=f"max|C_t - C_{{t-1}}| = {c_diff:.3e}",
                        detail=f"Step {t} (m_t=0): padding token shifted Conv1d state, evicting active history.",
                    )
                )

        a_violated = False
        b_violated = False
        if eff_a is not None:
            at = eff_a[t].astype(np.float64)
            if not np.all(np.isfinite(at)):
                a_violated = True
            elif at.ndim == 2 and at.shape[0] == at.shape[1]:
                a_violated = not np.array_equal(at, np.eye(at.shape[0], dtype=np.float64))
            else:
                a_violated = not np.array_equal(at, np.ones_like(at, dtype=np.float64))
        if eff_b is not None:
            bt = eff_b[t].astype(np.float64)
            if not np.all(np.isfinite(bt)):
                b_violated = True
            else:
                b_violated = not np.array_equal(bt, np.zeros_like(bt, dtype=np.float64))

        state_changed = not np.array_equal(s_prev, s_cur)
        s_diff = float(np.max(np.abs(s_cur.astype(np.float64) - s_prev.astype(np.float64))))

        if a_violated:
            causes.add(ShearCause.PAD_NONZERO_DT_DECAY)
            findings.append(
                ShearFinding(
                    step_idx=t,
                    layer_idx=0,
                    beam_idx=0,
                    cause=ShearCause.PAD_NONZERO_DT_DECAY,
                    expected="A_t == I on m_t=0 (zero decay)",
                    observed=f"A_t != I (max|S_t - S_{{t-1}}|={s_diff:.3e})",
                    detail=f"Step {t} (m_t=0): non-identity transition A_t on padding token.",
                )
            )
        if b_violated:
            causes.add(ShearCause.PAD_UNMASKED_STATE_WRITE)
            findings.append(
                ShearFinding(
                    step_idx=t,
                    layer_idx=0,
                    beam_idx=0,
                    cause=ShearCause.PAD_UNMASKED_STATE_WRITE,
                    expected="B_t == 0 on m_t=0 (zero additive write)",
                    observed=f"B_t != 0 (max|S_t - S_{{t-1}}|={s_diff:.3e})",
                    detail=f"Step {t} (m_t=0): non-zero additive write B_t on padding token.",
                )
            )

        if state_changed and not a_violated and not b_violated:
            prev_norm = float(np.linalg.norm(s_prev.astype(np.float64)))
            cur_norm = float(np.linalg.norm(s_cur.astype(np.float64)))
            if prev_norm > 0.0 and cur_norm < prev_norm:
                cause = ShearCause.PAD_NONZERO_DT_DECAY
                detail = (
                    f"Step {t} (m_t=0): recurrent state decayed (||S|| {prev_norm:.4f} -> {cur_norm:.4f}, "
                    f"max_diff={s_diff:.3e})."
                )
            else:
                cause = ShearCause.PAD_UNMASKED_STATE_WRITE
                detail = (
                    f"Step {t} (m_t=0): recurrent state mutated on padding token "
                    f"(max_diff={s_diff:.3e})."
                )
            causes.add(cause)
            findings.append(
                ShearFinding(
                    step_idx=t,
                    layer_idx=0,
                    beam_idx=0,
                    cause=cause,
                    expected="S_t == S_{t-1} (exact 0-ULP freeze on m_t=0)",
                    observed=f"max|S_t - S_{{t-1}}| = {s_diff:.3e}",
                    detail=detail,
                )
            )

    sorted_causes = sorted(causes, key=lambda c: c.value)
    if sorted_causes:
        return VerificationReport(
            verdict=Verdict.COUNTEREXAMPLE,
            causes=sorted_causes,
            contract=contract,
            total_steps_checked=t_steps,
            total_layers_checked=1,
            findings=findings,
            metadata={"padded_steps": padded_steps},
            summary=(
                f"COUNTEREXAMPLE: {len(findings)} padding stutter violation(s) "
                f"({', '.join(c.value for c in sorted_causes)})."
            ),
        )

    return VerificationReport(
        verdict=Verdict.PROVEN,
        causes=[],
        contract=contract,
        total_steps_checked=t_steps,
        total_layers_checked=1,
        metadata={"padded_steps": padded_steps},
        summary=(
            f"PROVEN: exact 0-ULP mask-zero stutter identity holds across "
            f"{padded_steps} padded step(s) out of {t_steps} total steps."
        ),
    )
