"""Framework-agnostic captured-tensor `.npz` rollback snapshot verifier.

Allows ANY inference engine (vLLM, SGLang, TensorRT-LLM, llama.cpp, custom PyTorch)
to export raw NumPy arrays of cropped vs clean-reference cache tensors and verify
exact substate horizon alignment without needing `torch` or `transformers` installed.

Enforces strict input validation:
  - Finite, non-negative tolerances (`state_atol`, `state_rtol`, `logit_atol`, `logit_rtol`)
  - Exact scalar integer horizons (rejects bools, floats, multi-dim arrays, negative ints)
  - Rejects complex/bool/empty tensors and half-supplied optional pairs
  - Exact integer comparison when both arrays are integer dtypes (avoids float64 2^53 rounding)
  - Non-finite observed tensors (`NaN`/`Inf`) return `COUNTEREXAMPLE` (never uncaught exception!)
  - Independently validates `kv_horizon`, `linear_reported_horizon`, `rec`, `conv`, and `logits`
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from stateshear.models import (
    LayerKind,
    PaddingContract,
    ShearCause,
    ShearFinding,
    SubstateHorizon,
    Verdict,
    VerificationReport,
)


def _validate_int_scalar(val: Any, name: str) -> int:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be an integer, not bool")
    if isinstance(val, int):
        if val < 0:
            raise ValueError(f"{name} must be >= 0, got {val}")
        return val
    arr = np.asarray(val)
    if arr.ndim != 0:
        raise ValueError(f"{name} must be a 0-D scalar integer, got shape {arr.shape}")
    if np.issubdtype(arr.dtype, np.bool_) or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must have integer dtype (not bool/float), got {arr.dtype}")
    out = int(arr.item())
    if out < 0:
        raise ValueError(f"{name} must be >= 0, got {out}")
    return out


def _validate_numeric_tensor(arr: Any, name: str) -> np.ndarray[Any, Any]:
    out = np.asarray(arr)
    if out.size == 0:
        raise ValueError(f"Captured tensor {name!r} is empty (size=0); refusing vacuous check")
    if np.iscomplexobj(out) or np.issubdtype(out.dtype, np.bool_):
        raise ValueError(f"Captured tensor {name!r} must be real numeric, got dtype={out.dtype}")
    if not (np.issubdtype(out.dtype, np.floating) or np.issubdtype(out.dtype, np.integer)):
        raise ValueError(f"Captured tensor {name!r} has unsupported dtype={out.dtype}")
    return out


def _compare_pair(
    obs_raw: np.ndarray[Any, Any],
    ref_raw: np.ndarray[Any, Any],
    *,
    obs_name: str,
    ref_name: str,
    atol: float,
    rtol: float,
) -> tuple[bool, float, bool]:
    """Return `(within_tol, max_abs_diff, obs_nonfinite)`.

    Preserves exact integer comparison when both arrays are integer dtypes!
    Raises `ValueError` if reference itself is non-finite or shapes mismatch.
    """
    obs = _validate_numeric_tensor(obs_raw, obs_name)
    ref = _validate_numeric_tensor(ref_raw, ref_name)
    if obs.shape != ref.shape:
        raise ValueError(f"{obs_name} shape {obs.shape} != {ref_name} shape {ref.shape}")

    if np.issubdtype(obs.dtype, np.integer) and np.issubdtype(ref.dtype, np.integer):
        if np.array_equal(obs, ref):
            return True, 0.0, False
        # Compute exact Python-int max abs diff for large int64/uint64 without float64 loss
        max_diff = max(abs(int(a) - int(b)) for a, b in zip(obs.ravel(), ref.ravel(), strict=True))
        max_ref = max(abs(int(b)) for b in ref.ravel())
        within = max_diff <= atol + rtol * max_ref
        return within, float(max_diff), False

    ref_f = ref.astype(np.float64, copy=False)
    if not np.all(np.isfinite(ref_f)):
        raise ValueError(f"Reference tensor {ref_name!r} contains NaN or Inf values")

    obs_f = obs.astype(np.float64, copy=False)
    if not np.all(np.isfinite(obs_f)):
        return False, float("inf"), True

    diff = np.abs(obs_f - ref_f)
    tol = atol + rtol * np.abs(ref_f)
    within = bool(np.all(diff <= tol))
    return within, float(np.max(diff)), False


def verify_captured_rollback_arrays(
    *,
    kv_horizon: int,
    linear_reported_horizon: int,
    target_horizon: int,
    stale_horizon: int,
    rec_cropped: np.ndarray[Any, Any],
    rec_ref_target: np.ndarray[Any, Any],
    rec_ref_stale: np.ndarray[Any, Any] | None = None,
    conv_cropped: np.ndarray[Any, Any] | None = None,
    conv_ref_target: np.ndarray[Any, Any] | None = None,
    logits_cropped: np.ndarray[Any, Any] | None = None,
    logits_ref_target: np.ndarray[Any, Any] | None = None,
    state_atol: float = 1e-5,
    state_rtol: float = 1e-5,
    logit_atol: float = 1e-4,
    logit_rtol: float = 1e-4,
) -> VerificationReport:
    """Verify captured rollback cache snapshots from any runtime against clean references."""
    kv_h = _validate_int_scalar(kv_horizon, "kv_horizon")
    lin_rep = _validate_int_scalar(linear_reported_horizon, "linear_reported_horizon")
    tgt_h = _validate_int_scalar(target_horizon, "target_horizon")
    stale_h = _validate_int_scalar(stale_horizon, "stale_horizon")

    for tname, tval in (
        ("state_atol", state_atol),
        ("state_rtol", state_rtol),
        ("logit_atol", logit_atol),
        ("logit_rtol", logit_rtol),
    ):
        if isinstance(tval, bool) or not np.isfinite(tval) or tval < 0.0:
            raise ValueError(f"{tname} must be finite and >= 0.0, got {tval!r}")

    if (conv_cropped is None) != (conv_ref_target is None):
        raise ValueError("conv_cropped and conv_ref_target must either both be provided or both omitted")
    if (logits_cropped is None) != (logits_ref_target is None):
        raise ValueError(
            "logits_cropped and logits_ref_target must either both be provided or both omitted"
        )

    rec_ok, rec_diff_target, rec_nonfinite = _compare_pair(
        rec_cropped,
        rec_ref_target,
        obs_name="rec_cropped",
        ref_name="rec_ref_target",
        atol=state_atol,
        rtol=state_rtol,
    )

    rec_diff_stale: float | None = None
    rec_matches_stale = False
    if rec_ref_stale is not None:
        if rec_nonfinite:
            _validate_numeric_tensor(rec_ref_stale, "rec_ref_stale")
            rec_diff_stale = float("inf")
        else:
            rec_matches_stale, rec_diff_stale, _ = _compare_pair(
                rec_cropped,
                rec_ref_stale,
                obs_name="rec_cropped",
                ref_name="rec_ref_stale",
                atol=state_atol,
                rtol=state_rtol,
            )

    conv_ok: bool | None = None
    conv_diff_target: float | None = None
    conv_nonfinite = False
    if conv_cropped is not None and conv_ref_target is not None:
        conv_ok, conv_diff_target, conv_nonfinite = _compare_pair(
            conv_cropped,
            conv_ref_target,
            obs_name="conv_cropped",
            ref_name="conv_ref_target",
            atol=state_atol,
            rtol=state_rtol,
        )

    logit_ok: bool | None = None
    logit_err: float | None = None
    logit_nonfinite = False
    if logits_cropped is not None and logits_ref_target is not None:
        logit_ok, logit_err, logit_nonfinite = _compare_pair(
            logits_cropped,
            logits_ref_target,
            obs_name="logits_cropped",
            ref_name="logits_ref_target",
            atol=logit_atol,
            rtol=logit_rtol,
        )

    causes: list[ShearCause] = []
    findings: list[ShearFinding] = []

    def _record(cause: ShearCause, layer_idx: int, expected: str, observed: str, detail: str) -> None:
        if cause not in causes:
            causes.append(cause)
        findings.append(
            ShearFinding(
                step_idx=0,
                layer_idx=layer_idx,
                beam_idx=0,
                cause=cause,
                expected=expected,
                observed=observed,
                detail=detail,
            )
        )

    rewound_to_stale = (
        not rec_ok
        and not rec_nonfinite
        and rec_diff_stale is not None
        and (rec_matches_stale or rec_diff_stale <= max(state_atol, rec_diff_target * 0.01))
    )
    rec_horizon: int | None = stale_h if rewound_to_stale else (tgt_h if rec_ok else None)
    conv_horizon: int | None = tgt_h if (conv_ok is True) else None

    substates: list[SubstateHorizon] = [
        SubstateHorizon(
            layer_idx=0,
            layer_kind=LayerKind.LINEAR_RECURRENT,
            beam_idx=0,
            expected_horizon=tgt_h,
            conv_horizon=conv_horizon,
            recurrent_horizon=rec_horizon,
            reported_seq_length=lin_rep,
        ),
        SubstateHorizon(
            layer_idx=1,
            layer_kind=LayerKind.FULL_ATTENTION,
            beam_idx=0,
            expected_horizon=tgt_h,
            kv_horizon=kv_h,
            reported_seq_length=kv_h,
        ),
    ]

    # 1. Independently validate KV horizon
    if kv_h != tgt_h:
        _record(
            ShearCause.HYBRID_HORIZON_SHEAR,
            1,
            f"kv_horizon={tgt_h}",
            f"kv_horizon={kv_h}",
            "Captured KV cache horizon does not match target rollback horizon.",
        )

    # 2. Independently validate linear_reported_horizon (ALWAYS, even if tensors match!)
    if lin_rep != tgt_h:
        _record(
            ShearCause.REPORTED_LENGTH_LIE,
            0,
            f"linear_reported_horizon={tgt_h}",
            f"linear_reported_horizon={lin_rep}",
            f"Linear layer reported horizon {lin_rep} disagrees with target rollback horizon {tgt_h}.",
        )

    # 3. Validate recurrent state
    if not rec_ok:
        obs_desc = (
            "NaN/Inf in rec_cropped"
            if rec_nonfinite
            else (
                f"rec_diff_target={rec_diff_target:.3e}, "
                f"rec_diff_stale={rec_diff_stale if rec_diff_stale is not None else 'n/a'}, "
                f"reported={lin_rep}"
            )
        )
        _record(
            ShearCause.HYBRID_HORIZON_SHEAR,
            0,
            f"recurrent state at t={tgt_h} (atol={state_atol:.1e}, rtol={state_rtol:.1e})",
            obs_desc,
            "Captured recurrent state diverged from clean reference at target rollback horizon.",
        )
        if conv_ok is True:
            _record(
                ShearCause.CONV_RECURRENT_INTRA_SHEAR,
                0,
                f"conv_horizon == recurrent_horizon == {tgt_h}",
                f"conv=t{tgt_h}, recurrent={'t' + str(stale_h) if rewound_to_stale else 'corrupted'}",
                "Intra-layer shear: Conv1d matches target horizon while recurrent state diverged.",
            )
        if rewound_to_stale:
            _record(
                ShearCause.INSUFFICIENT_ROLLBACK_HISTORY,
                0,
                f"snapshot at t={tgt_h}",
                f"rewound to stale snapshot t={stale_h} (diff={rec_diff_stale:.3e})",
                f"Recurrent state rewound to chunk-entry snapshot t={stale_h}.",
            )
        if lin_rep == tgt_h:
            _record(
                ShearCause.REPORTED_LENGTH_LIE,
                0,
                f"reported horizon reflects sheared recurrent state (not {tgt_h})",
                f"linear_reported_horizon={lin_rep} despite divergent recurrent state",
                "Linear layer claimed target rollback horizon even though recurrent state sheared.",
            )

    # 4. Validate Conv1d state
    if conv_ok is False:
        _record(
            ShearCause.CONV_PROVENANCE_MISMATCH,
            0,
            f"conv state at t={tgt_h} (atol={state_atol:.1e}, rtol={state_rtol:.1e})",
            "NaN/Inf in conv_cropped" if conv_nonfinite else f"conv_diff_target={conv_diff_target:.3e}",
            "Captured Conv1d state diverged from clean reference at target rollback horizon.",
        )

    # 5. Validate logits
    if logit_ok is False:
        _record(
            ShearCause.SEMIGROUP_ASSOCIATIVITY_DRIFT,
            0,
            f"logit_err within atol={logit_atol:.1e}, rtol={logit_rtol:.1e}",
            "NaN/Inf in logits_cropped" if logit_nonfinite else f"logit_err={logit_err:.3e}",
            "Captured next-token logits diverged from clean reference beyond tolerance.",
        )

    meta: dict[str, str | int | float | bool] = {
        "kv_horizon": kv_h,
        "linear_reported_horizon": lin_rep,
        "target_horizon": tgt_h,
        "stale_horizon": stale_h,
        "rec_diff_target": rec_diff_target if np.isfinite(rec_diff_target) else "inf",
    }
    if rec_diff_stale is not None:
        meta["rec_diff_stale"] = rec_diff_stale if np.isfinite(rec_diff_stale) else "inf"
    if conv_diff_target is not None:
        meta["conv_diff_target"] = conv_diff_target if np.isfinite(conv_diff_target) else "inf"
    if logit_err is not None:
        meta["logit_err"] = logit_err if np.isfinite(logit_err) else "inf"

    unique_causes = sorted(set(causes), key=lambda c: c.value)
    verdict = Verdict.COUNTEREXAMPLE if unique_causes else Verdict.PROVEN
    rec_label = f"t{rec_horizon}" if rec_horizon is not None else "corrupted"
    return VerificationReport(
        verdict=verdict,
        causes=unique_causes,
        contract=PaddingContract.ARBITRARY_MASK,
        total_steps_checked=1,
        total_layers_checked=2,
        findings=findings,
        substates=substates,
        metadata=meta,
        summary=(
            f"{verdict.value}: captured rollback trace "
            f"(KV={kv_h}, reported={lin_rep}, rec={rec_label}, "
            f"rec_diff={rec_diff_target:.2e})."
        ),
    )


def verify_captured_rollback_npz(
    npz_path: str | Path,
    *,
    state_atol: float = 1e-5,
    state_rtol: float = 1e-5,
    logit_atol: float = 1e-4,
    logit_rtol: float = 1e-4,
) -> VerificationReport:
    """Load and verify a captured `.npz` rollback snapshot archive (allow_pickle=False)."""
    path = Path(npz_path)
    with np.load(path, allow_pickle=False) as data:
        required = (
            "kv_horizon",
            "linear_reported_horizon",
            "target_horizon",
            "stale_horizon",
            "rec_cropped",
            "rec_ref_target",
        )
        keys = set(data.files)
        missing = [k for k in required if k not in keys]
        if missing:
            raise ValueError(f"Captured NPZ {path} is missing required keys: {missing}")

        if ("conv_cropped" in keys) != ("conv_ref_target" in keys):
            raise ValueError(
                f"Captured NPZ {path} contains only half of optional pair (conv_cropped, conv_ref_target)"
            )
        if ("logits_cropped" in keys) != ("logits_ref_target" in keys):
            raise ValueError(
                f"Captured NPZ {path} contains only half of optional pair (logits_cropped, logits_ref_target)"
            )

        return verify_captured_rollback_arrays(
            kv_horizon=_validate_int_scalar(data["kv_horizon"], "kv_horizon"),
            linear_reported_horizon=_validate_int_scalar(
                data["linear_reported_horizon"], "linear_reported_horizon"
            ),
            target_horizon=_validate_int_scalar(data["target_horizon"], "target_horizon"),
            stale_horizon=_validate_int_scalar(data["stale_horizon"], "stale_horizon"),
            rec_cropped=data["rec_cropped"],
            rec_ref_target=data["rec_ref_target"],
            rec_ref_stale=data["rec_ref_stale"] if "rec_ref_stale" in keys else None,
            conv_cropped=data["conv_cropped"] if "conv_cropped" in keys else None,
            conv_ref_target=data["conv_ref_target"] if "conv_ref_target" in keys else None,
            logits_cropped=data["logits_cropped"] if "logits_cropped" in keys else None,
            logits_ref_target=data["logits_ref_target"] if "logits_ref_target" in keys else None,
            state_atol=state_atol,
            state_rtol=state_rtol,
            logit_atol=logit_atol,
            logit_rtol=logit_rtol,
        )
