"""Engine 3: Exact Integer Conv1d(W) Provenance & Optional BF16-Safe CRC-16-CCITT Sentinel.

Two modes:
  1. **Primary Exact Provenance (`verify_conv_window_exact`)**:
     Zero-collision verification over 1-indexed active-token ordinals AND exact
     `(beam_id, active_pos)` pairs: given an active/padding binary mask and `kernel_size=W`,
     the terminal shift-register window MUST equal the last `W - 1` active ordinals
     (left-padded with `0` when fewer than `W - 1` active tokens exist).
     Accepts BOTH 1D `(W-1,)` active-ordinal arrays AND 2D `(W-1, 2)` `(beam_id, active_pos)`
     arrays (catches cross-beam contamination even at identical active positions!).
  2. **Optional BF16-Safe Diagnostic Probe (`encode_conv_sentinel_bf16`, `decode_conv_sentinel_bf16`)**:
     Encodes `(beam_id: 16b, active_pos: 16b, crc16_ccitt: 16b)` = 48 bits tiled across `dim >= 48`
     bipolar `{-amplitude, +amplitude}` channels (`amplitude in [1e-2, 1e4]` so BF16/FP16
     preserves exact sign bits). Every single-bit flip across ALL `dim` channels is rejected!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from stateshear.models import (
    ShearCause,
    ShearFinding,
    Verdict,
    VerificationReport,
)


@dataclass(frozen=True)
class ConvTag:
    """Exact provenance identifier for one Conv1d shift-register slot."""

    beam_id: int
    active_pos: int


def crc16_ccitt(data: bytes) -> int:
    """Standard CRC-16/CCITT-FALSE (poly=0x1021, init=0xFFFF)."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = (((crc << 1) ^ 0x1021) & 0xFFFF) if (crc & 0x8000) else ((crc << 1) & 0xFFFF)
    return crc


def encode_conv_sentinel_bf16(
    tag: ConvTag,
    *,
    dim: int = 48,
    amplitude: float = 8.0,
) -> NDArray[np.float32]:
    """Encode `ConvTag(beam_id, active_pos)` into a `dim >= 48` BF16-safe bipolar sentinel."""
    if dim < 48:
        raise ValueError(f"Sentinel dimension must be >= 48, got {dim}")
    if not (0 <= tag.beam_id <= 0xFFFF):
        raise ValueError(f"beam_id must be in [0, 65535], got {tag.beam_id}")
    if not (0 <= tag.active_pos <= 0xFFFF):
        raise ValueError(f"active_pos must be in [0, 65535], got {tag.active_pos}")
    if not np.isfinite(amplitude) or amplitude < 1e-2 or amplitude > 1e4:
        raise ValueError(
            f"amplitude must be in [1e-2, 1e4] for reliable BF16/FP16 sign survival, got {amplitude}"
        )

    payload = tag.beam_id.to_bytes(2, "big") + tag.active_pos.to_bytes(2, "big")
    checksum = crc16_ccitt(payload)
    word48 = (tag.beam_id << 32) | (tag.active_pos << 16) | checksum

    base48 = np.empty(48, dtype=np.float32)
    for i in range(48):
        bit = (word48 >> (47 - i)) & 1
        base48[i] = amplitude if bit == 1 else -amplitude

    if dim == 48:
        return base48

    # Tile base48 across all `dim` channels so EVERY channel flip is detected on decode!
    out = np.empty(dim, dtype=np.float32)
    for idx in range(dim):
        out[idx] = base48[idx % 48]
    return out


def decode_conv_sentinel_bf16(
    vec: NDArray[Any],
    *,
    min_magnitude: float = 1e-3,
) -> ConvTag | None:
    """Decode a `dim >= 48` bipolar sentinel vector and verify CRC-16-CCITT + tiled parity."""
    raw = np.asarray(vec)
    if raw.ndim != 1 or raw.shape[0] < 48:
        return None
    if np.issubdtype(raw.dtype, np.bool_) or np.iscomplexobj(raw):
        return None
    try:
        arr = raw.astype(np.float32)
    except (TypeError, ValueError):
        return None
    if not np.all(np.isfinite(arr)):
        return None
    if float(np.min(np.abs(arr))) < min_magnitude:
        return None

    signs = arr > 0.0
    # Verify all tiled channels match base48 signs (catches ANY single-bit flip in [0, dim)!)
    for idx in range(48, arr.shape[0]):
        if bool(signs[idx]) != bool(signs[idx % 48]):
            return None

    word48 = 0
    for i in range(48):
        word48 = (word48 << 1) | (1 if bool(signs[i]) else 0)

    beam_id = (word48 >> 32) & 0xFFFF
    active_pos = (word48 >> 16) & 0xFFFF
    recv_crc = word48 & 0xFFFF
    payload = beam_id.to_bytes(2, "big") + active_pos.to_bytes(2, "big")
    if crc16_ccitt(payload) != recv_crc:
        return None
    return ConvTag(beam_id=beam_id, active_pos=active_pos)


def _trailing_zero_count(mask_list: list[int]) -> int:
    count = 0
    for v in reversed(mask_list):
        if v == 0:
            count += 1
        else:
            break
    return count


def verify_conv_window_exact(
    attention_mask: NDArray[Any],
    observed_conv_tags: NDArray[Any],
    *,
    kernel_size: int = 4,
    beam_id: int = 0,
) -> VerificationReport:
    """Exact zero-collision Conv1d(W) shift-register provenance verifier.

    Active tokens are numbered 1, 2, ..., N_active in active-token order.
    Supports BOTH:
      - 1D `(W - 1,)` integer active-ordinal tags `[p_1, ..., p_{W-1}]`, and
      - 2D `(W - 1, 2)` integer `(beam_id, active_pos)` provenance pairs (catches cross-beam
        contamination even when two beams share the exact same active ordinal!).
    """
    if kernel_size < 1:
        raise ValueError(f"kernel_size must be >= 1, got {kernel_size}")

    mask = np.asarray(attention_mask)
    if mask.ndim != 1 or not (np.issubdtype(mask.dtype, np.integer) or np.issubdtype(mask.dtype, np.bool_)):
        raise ValueError("attention_mask must be a 1D integer or bool array of {0, 1}")
    mask_list = [int(x) for x in mask.tolist()]
    if any(x not in (0, 1) for x in mask_list):
        raise ValueError("attention_mask must contain only 0 and 1")

    slots = kernel_size - 1
    obs = np.asarray(observed_conv_tags)
    if np.issubdtype(obs.dtype, np.bool_) or not np.issubdtype(obs.dtype, np.integer):
        raise ValueError("observed_conv_tags must be an integer array (not bool or float)")

    if slots == 0:
        if obs.size != 0:
            raise ValueError(f"kernel_size=1 has 0 shift-register slots, got shape {obs.shape}")
        return VerificationReport(
            verdict=Verdict.PROVEN,
            causes=[],
            total_steps_checked=len(mask_list),
            total_layers_checked=1,
            summary="PROVEN: kernel_size=1 requires 0 Conv1d history slots.",
        )

    active_count = sum(mask_list)
    active_ordinals = list(range(1, active_count + 1))
    expected_pos = active_ordinals[-slots:]
    if len(expected_pos) < slots:
        expected_pos = [0] * (slots - len(expected_pos)) + expected_pos

    trailing_zeros = _trailing_zero_count(mask_list)
    step_idx = max(0, len(mask_list) - 1)

    if obs.ndim == 2 and obs.shape == (slots, 2):
        expected_pairs = [(beam_id if p > 0 else 0, p) for p in expected_pos]
        obs_pairs = [(int(row[0]), int(row[1])) for row in obs.tolist()]
        if obs_pairs == expected_pairs:
            return VerificationReport(
                verdict=Verdict.PROVEN,
                causes=[],
                total_steps_checked=len(mask_list),
                total_layers_checked=1,
                metadata={"kernel_size": kernel_size, "beam_id": beam_id, "mode": "beam_and_pos"},
                summary=(
                    f"PROVEN: Conv1d(W={kernel_size}) exact (beam, pos) window {obs_pairs} "
                    "matches terminal active tokens."
                ),
            )
        foreign_beam = any(
            ob != eb and op > 0
            for (ob, op), (eb, _) in zip(obs_pairs, expected_pairs, strict=True)
        )
        obs_pos = [p for _, p in obs_pairs]
        shift = min(trailing_zeros, slots)
        evicted = (
            trailing_zeros > 0
            and expected_pos[-1] != 0
            and obs_pos == (expected_pos[shift:] + [0] * shift)
        )
        if foreign_beam:
            cause = ShearCause.BEAM_HISTORY_UNREORDERED
            detail = (
                f"Conv1d(W={kernel_size}) beam {beam_id} contains foreign-beam provenance "
                f"(observed={obs_pairs}, expected={expected_pairs})."
            )
        elif evicted:
            cause = ShearCause.PAD_CONV_SHIFT_EVICTION
            detail = (
                f"Conv1d(W={kernel_size}) right-padding shifted {trailing_zeros} zero(s) "
                f"into shift register, evicting active provenance (observed={obs_pairs}, expected={expected_pairs})."
            )
        else:
            cause = ShearCause.CONV_PROVENANCE_MISMATCH
            detail = f"Conv1d(W={kernel_size}) window {obs_pairs} != expected {expected_pairs}."
        return VerificationReport(
            verdict=Verdict.COUNTEREXAMPLE,
            causes=[cause],
            total_steps_checked=len(mask_list),
            total_layers_checked=1,
            findings=[
                ShearFinding(
                    step_idx=step_idx,
                    layer_idx=0,
                    beam_idx=beam_id,
                    cause=cause,
                    expected=str(expected_pairs),
                    observed=str(obs_pairs),
                    detail=detail,
                )
            ],
            summary=f"COUNTEREXAMPLE ({cause.value}): Conv1d window {obs_pairs} != expected {expected_pairs}.",
        )

    if obs.ndim == 1 and obs.shape == (slots,):
        obs_list = [int(x) for x in obs.tolist()]
        if obs_list == expected_pos:
            return VerificationReport(
                verdict=Verdict.PROVEN,
                causes=[],
                total_steps_checked=len(mask_list),
                total_layers_checked=1,
                metadata={"kernel_size": kernel_size, "beam_id": beam_id, "mode": "pos_only"},
                summary=(
                    f"PROVEN: Conv1d(W={kernel_size}) shift-register window {obs_list} "
                    "matches exact terminal active tokens."
                ),
            )
        shift = min(trailing_zeros, slots)
        evicted = (
            trailing_zeros > 0
            and expected_pos[-1] != 0
            and obs_list == (expected_pos[shift:] + [0] * shift)
        )
        cause = ShearCause.PAD_CONV_SHIFT_EVICTION if evicted else ShearCause.CONV_PROVENANCE_MISMATCH
        return VerificationReport(
            verdict=Verdict.COUNTEREXAMPLE,
            causes=[cause],
            total_steps_checked=len(mask_list),
            total_layers_checked=1,
            findings=[
                ShearFinding(
                    step_idx=step_idx,
                    layer_idx=0,
                    beam_idx=beam_id,
                    cause=cause,
                    expected=str(expected_pos),
                    observed=str(obs_list),
                    detail=(
                        f"Conv1d(W={kernel_size}) window is {obs_list}, expected {expected_pos} "
                        f"({cause.value})."
                    ),
                )
            ],
            summary=f"COUNTEREXAMPLE ({cause.value}): Conv1d window {obs_list} != expected {expected_pos}.",
        )

    raise ValueError(
        f"observed_conv_tags shape {obs.shape} must be ({slots},) or ({slots}, 2) for kernel_size={kernel_size}"
    )
