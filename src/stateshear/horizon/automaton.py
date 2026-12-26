"""Engine 1: Per-beam, per-layer, per-substate hybrid horizon & lineage automaton.

Models exact integer token horizons and exact prefix lineages (tuples of unique token IDs)
across heterogeneous layers (`FULL_ATTENTION`, `SLIDING_ATTENTION`, `LINEAR_RECURRENT`,
`MAMBA_SSM`) under:
  - `PREFILL(num_tokens, attention_mask)`
  - `CHUNK_STEP(num_tokens)` (e.g. MTP / speculative draft verification chunk)
  - `DECODE(1)`
  - `CROP(crop_delta < 0)` (speculative rejection rollback)
  - `REORDER_BEAMS(beam_indices)` (beam search selection / duplication)
  - `RESET()`

Directly models and catches BOTH live unfixed `transformers==5.27.1` bugs:
  1. `recurrent_states_to_keep=k`: reproduces `Qwen3Next` / `Qwen3.5` / `Bamba` / `Jamba` /
     `GraniteMoeHybrid` / `FalconH1` / `NemotronH` `LinearAttentionLayer` saving only 1
     pre-call snapshot + `k` trailing snapshots per multi-token call (with `k=0` default).
  2. `unreordered_beam_history=True`: reproduces `LinearAttentionCacheLayerMixin.reorder_cache`
     leaving `recurrent_states_history` in the OLD beam order — caught immediately on
     `REORDER_BEAMS` (latent history audit) AND on subsequent `CROP`.
  3. `aliased_beam_storage=True`: duplicated beams (`beam_indices=[0, 0]`) sharing one mutable
     state list so subsequent divergent writes genuinely propagate cross-beam corruption.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from stateshear.models import (
    BoundedSweepSummary,
    CacheOp,
    CacheOpKind,
    LayerKind,
    PaddingContract,
    ShearCause,
    ShearFinding,
    SubstateHorizon,
    Verdict,
)

MAX_FINDINGS: int = 64


@dataclass(frozen=True)
class HybridCacheConfig:
    """Configuration of a hybrid model cache & optional fault-injection modes."""

    layer_kinds: tuple[LayerKind, ...] = (
        LayerKind.LINEAR_RECURRENT,
        LayerKind.FULL_ATTENTION,
    )
    conv_kernel_size: int = 4
    num_beams: int = 1
    sliding_window: int | None = None
    # Snapshot recording behavior for linear/SSM layers:
    # - None => full per-token history (exact reference behavior)
    # - int k >= 0 => `transformers` `recurrent_states_to_keep=k`:
    #   keeps pre-call snapshot + last k intermediate tokens of a multi-token call
    recurrent_states_to_keep: int | None = None
    unreordered_beam_history: bool = False
    aliased_beam_storage: bool = False
    right_pad_corrupts_conv: bool = False
    left_pad_corrupts_conv: bool = False
    padding_contract: PaddingContract = PaddingContract.ARBITRARY_MASK


@dataclass
class _BeamState:
    """Internal mutable state of one beam in one layer."""

    kv_lineage: list[int] = field(default_factory=list)
    conv_window: list[int] = field(default_factory=list)  # length <= conv_kernel_size - 1
    conv_history: list[list[int]] = field(default_factory=list)
    rec_lineage: list[int] = field(default_factory=list)
    rec_history: list[list[int]] = field(default_factory=list)
    reported_len: int = 0
    storage_id: int = 0


def _classify_padding_side(mask: list[int]) -> str:
    """Return 'none', 'left', 'right', 'both', 'interior', or 'all_zero' for binary {0, 1} mask."""
    if not mask or all(v == 1 for v in mask):
        return "none"
    if all(v == 0 for v in mask):
        return "all_zero"
    first_one = mask.index(1)
    last_one = len(mask) - 1 - mask[::-1].index(1)
    has_interior_zero = any(v == 0 for v in mask[first_one : last_one + 1])
    if has_interior_zero:
        return "interior"
    has_left = first_one > 0
    has_right = last_one < len(mask) - 1
    if has_left and has_right:
        return "both"
    return "left" if has_left else "right"


def _is_prefix(prefix: list[int] | tuple[int, ...], full: tuple[int, ...]) -> bool:
    return len(prefix) <= len(full) and tuple(prefix) == full[: len(prefix)]


def _is_suffix(suffix: list[int] | tuple[int, ...], full: tuple[int, ...]) -> bool:
    if not suffix:
        return True
    return len(suffix) <= len(full) and tuple(suffix) == full[-len(suffix) :]


def simulate_hybrid_schedule(
    schedule: list[CacheOp],
    config: HybridCacheConfig | None = None,
) -> tuple[Verdict, list[ShearCause], list[ShearFinding], list[SubstateHorizon]]:
    """Run exact integer horizon & prefix-lineage verification over a cache operation schedule."""
    cfg = config if config is not None else HybridCacheConfig()

    # Validate configuration up front (before empty-schedule check!)
    if cfg.num_beams < 1:
        raise ValueError(f"num_beams must be >= 1, got {cfg.num_beams}")
    if cfg.conv_kernel_size < 1:
        raise ValueError(f"conv_kernel_size must be >= 1, got {cfg.conv_kernel_size}")
    if cfg.sliding_window is not None and cfg.sliding_window < 1:
        raise ValueError(f"sliding_window must be >= 1 when set, got {cfg.sliding_window}")
    if cfg.recurrent_states_to_keep is not None and cfg.recurrent_states_to_keep < 0:
        raise ValueError(
            f"recurrent_states_to_keep must be >= 0 when set, got {cfg.recurrent_states_to_keep}"
        )

    n_layers = len(cfg.layer_kinds)
    if not schedule or n_layers == 0:
        return (
            Verdict.UNKNOWN,
            [ShearCause.EMPTY_SCHEDULE],
            [],
            [],
        )

    conv_slots = max(0, cfg.conv_kernel_size - 1)
    next_storage_id = 1

    # Ground-truth logical token lineage per beam (each active token gets a globally unique int ID!)
    beam_logical: list[list[int]] = [[] for _ in range(cfg.num_beams)]
    beam_tok_counters: list[int] = [1 for _ in range(cfg.num_beams)]

    layers: list[list[_BeamState]] = []
    for _ in range(n_layers):
        row: list[_BeamState] = []
        for _ in range(cfg.num_beams):
            row.append(_BeamState(storage_id=next_storage_id))
            next_storage_id += 1
        layers.append(row)

    findings: list[ShearFinding] = []
    causes_seen: set[ShearCause] = set()
    reported_keys: set[tuple[int, int, ShearCause]] = set()
    contract_violated = False
    effective_ops = 0

    def _add(finding: ShearFinding) -> None:
        causes_seen.add(finding.cause)
        key = (finding.layer_idx, finding.beam_idx, finding.cause)
        if key not in reported_keys and len(findings) < MAX_FINDINGS:
            reported_keys.add(key)
            findings.append(finding)

    for step_idx, op in enumerate(schedule):
        if op.kind in (CacheOpKind.PREFILL, CacheOpKind.CHUNK_STEP, CacheOpKind.DECODE):
            if op.kind == CacheOpKind.DECODE:
                if op.num_tokens not in (0, 1):
                    raise ValueError(
                        f"Step {step_idx}: DECODE expects num_tokens in {{0, 1}}, got {op.num_tokens}"
                    )
                n_tok = 1
            else:
                n_tok = op.num_tokens

            if n_tok == 0:
                if op.attention_mask is not None and len(op.attention_mask) != 0:
                    raise ValueError(
                        f"Step {step_idx}: attention_mask length ({len(op.attention_mask)}) != num_tokens (0)"
                    )
                continue

            effective_ops += 1
            mask = list(op.attention_mask) if op.attention_mask is not None else [1] * n_tok
            if len(mask) != n_tok:
                raise ValueError(
                    f"Step {step_idx}: attention_mask length ({len(mask)}) != num_tokens ({n_tok})"
                )
            if any(v not in (0, 1) for v in mask):
                raise ValueError(f"Step {step_idx}: attention_mask must contain only 0 and 1")

            pad_side = _classify_padding_side(mask)
            if cfg.padding_contract == PaddingContract.NO_PADDING and pad_side != "none":
                contract_violated = True
                _add(
                    ShearFinding(
                        step_idx=step_idx,
                        layer_idx=0,
                        beam_idx=0,
                        cause=ShearCause.PADDING_CONTRACT_VIOLATION,
                        expected="no padding (NO_PADDING contract)",
                        observed=f"padding_side={pad_side}",
                        detail=f"Step {step_idx} supplied {pad_side} padding under NO_PADDING contract.",
                    )
                )
                continue
            if cfg.padding_contract == PaddingContract.LEFT_PAD_ONLY and pad_side in (
                "right",
                "both",
                "interior",
                "all_zero",
            ):
                contract_violated = True
                _add(
                    ShearFinding(
                        step_idx=step_idx,
                        layer_idx=0,
                        beam_idx=0,
                        cause=ShearCause.PADDING_CONTRACT_VIOLATION,
                        expected="left padding only (LEFT_PAD_ONLY contract)",
                        observed=f"padding_side={pad_side}",
                        detail=f"Step {step_idx} supplied {pad_side} padding under LEFT_PAD_ONLY contract.",
                    )
                )
                continue

            # Precompute per-position padding side for precise left vs right fault injection
            first_one = mask.index(1) if 1 in mask else n_tok
            last_one = (n_tok - 1 - mask[::-1].index(1)) if 1 in mask else -1

            # Generate unique active token IDs per beam
            new_tokens_per_beam: list[list[int]] = []
            for b in range(cfg.num_beams):
                toks: list[int] = []
                for m_bit in mask:
                    if m_bit == 1:
                        tid = (b + 1) * 1_000_000 + beam_tok_counters[b]
                        beam_tok_counters[b] += 1
                        toks.append(tid)
                        beam_logical[b].append(tid)
                new_tokens_per_beam.append(toks)

            # Update each layer
            for l_idx, l_kind in enumerate(cfg.layer_kinds):
                for b in range(cfg.num_beams):
                    st = layers[l_idx][b]
                    toks = new_tokens_per_beam[b]
                    active_count = len(toks)

                    if l_kind in (LayerKind.FULL_ATTENTION, LayerKind.SLIDING_ATTENTION):
                        st.kv_lineage.extend(toks)
                        if (
                            l_kind == LayerKind.SLIDING_ATTENTION
                            and cfg.sliding_window is not None
                            and len(st.kv_lineage) > cfg.sliding_window
                        ):
                            del st.kv_lineage[: len(st.kv_lineage) - cfg.sliding_window]
                        st.reported_len += active_count
                    else:
                        # Linear / Mamba SSM layer:
                        # Only record recurrent snapshots when at least 1 active token advances state!
                        if active_count > 0:
                            pre_rec = list(st.rec_lineage)
                            if cfg.recurrent_states_to_keep is None:
                                cur = list(pre_rec)
                                for tid in toks:
                                    st.rec_history.append(list(cur))
                                    cur.append(tid)
                            else:
                                k = cfg.recurrent_states_to_keep
                                st.rec_history.append(list(pre_rec))
                                if active_count > 1 and k > 0:
                                    start_keep = max(1, active_count - k)
                                    for offset in range(start_keep, active_count):
                                        st.rec_history.append(pre_rec + toks[:offset])

                            st.rec_lineage.extend(toks)

                        # Push active tokens (and per-position poisoned padding zeros if faulty)
                        raw_conv_stream: list[int] = []
                        t_ptr = 0
                        for pos_i, m_bit in enumerate(mask):
                            if m_bit == 1:
                                raw_conv_stream.append(toks[t_ptr])
                                t_ptr += 1
                            else:
                                is_all_zero = first_one == n_tok
                                is_left_pos = pos_i < first_one and not is_all_zero
                                is_right_or_interior = pos_i > last_one and not is_all_zero
                                is_interior = first_one < pos_i < last_one
                                inject_zero = (
                                    (is_all_zero and (cfg.left_pad_corrupts_conv or cfg.right_pad_corrupts_conv))
                                    or (is_left_pos and cfg.left_pad_corrupts_conv)
                                    or ((is_right_or_interior or is_interior) and cfg.right_pad_corrupts_conv)
                                )
                                if inject_zero and conv_slots > 0:
                                    raw_conv_stream.append(0)

                        for val in raw_conv_stream:
                            st.conv_history.append(list(st.conv_window))
                            if conv_slots > 0:
                                st.conv_window.append(val)
                                if len(st.conv_window) > conv_slots:
                                    del st.conv_window[: len(st.conv_window) - conv_slots]
                            if val == 0 and conv_slots > 0:
                                _add(
                                    ShearFinding(
                                        step_idx=step_idx,
                                        layer_idx=l_idx,
                                        beam_idx=b,
                                        cause=ShearCause.PAD_CONV_SHIFT_EVICTION,
                                        expected="active tokens only (padding masked)",
                                        observed=f"conv_window={st.conv_window}",
                                        detail=(
                                            f"Layer {l_idx} beam {b}: {pad_side}-padding pushed "
                                            "zero vector into Conv1d shift register, evicting active history."
                                        ),
                                    )
                                )

                        st.reported_len += active_count

        elif op.kind == CacheOpKind.CROP:
            delta = op.crop_delta
            if delta == 0:
                continue
            effective_ops += 1
            k_drop = -delta
            for b in range(cfg.num_beams):
                if k_drop > len(beam_logical[b]):
                    raise ValueError(
                        f"Step {step_idx}: crop({delta}) exceeds logical length {len(beam_logical[b])}"
                    )
                beam_logical[b] = beam_logical[b][:-k_drop]

            for l_idx, l_kind in enumerate(cfg.layer_kinds):
                for b in range(cfg.num_beams):
                    st = layers[l_idx][b]
                    if l_kind in (LayerKind.FULL_ATTENTION, LayerKind.SLIDING_ATTENTION):
                        if k_drop <= len(st.kv_lineage):
                            del st.kv_lineage[-k_drop:]
                        else:
                            if l_kind == LayerKind.SLIDING_ATTENTION and cfg.sliding_window is not None:
                                _add(
                                    ShearFinding(
                                        step_idx=step_idx,
                                        layer_idx=l_idx,
                                        beam_idx=b,
                                        cause=ShearCause.INSUFFICIENT_ROLLBACK_HISTORY,
                                        expected=f"at least {k_drop} retained sliding-window KV entries",
                                        observed=f"{len(st.kv_lineage)} entry/entries retained (window={cfg.sliding_window})",
                                        detail=(
                                            f"Layer {l_idx} beam {b}: crop({delta}) exceeded retained "
                                            f"sliding window depth ({len(st.kv_lineage)})."
                                        ),
                                    )
                                )
                            st.kv_lineage.clear()
                        st.reported_len = max(0, st.reported_len - k_drop)
                    else:
                        st.reported_len = max(0, st.reported_len - k_drop)
                        if k_drop <= len(st.conv_history):
                            st.conv_window[:] = st.conv_history[-k_drop]
                            del st.conv_history[-k_drop:]
                        else:
                            st.conv_window.clear()
                            st.conv_history.clear()

                        if k_drop <= len(st.rec_history):
                            st.rec_lineage[:] = st.rec_history[-k_drop]
                            del st.rec_history[-k_drop:]
                        else:
                            _add(
                                ShearFinding(
                                    step_idx=step_idx,
                                    layer_idx=l_idx,
                                    beam_idx=b,
                                    cause=ShearCause.INSUFFICIENT_ROLLBACK_HISTORY,
                                    expected=f"at least {k_drop} recurrent snapshots",
                                    observed=f"{len(st.rec_history)} snapshot(s) retained",
                                    detail=(
                                        f"Layer {l_idx} beam {b}: crop({delta}) requested beyond "
                                        f"recurrent snapshot history depth ({len(st.rec_history)})."
                                    ),
                                )
                            )
                            st.rec_lineage.clear()
                            st.rec_history.clear()

        elif op.kind == CacheOpKind.REORDER_BEAMS:
            effective_ops += 1
            if op.beam_indices is None or len(op.beam_indices) != cfg.num_beams:
                raise ValueError(
                    f"Step {step_idx}: REORDER_BEAMS requires beam_indices of length {cfg.num_beams}"
                )
            b_idx = list(op.beam_indices)
            if any(i < 0 or i >= cfg.num_beams for i in b_idx):
                raise ValueError(f"Step {step_idx}: beam_indices out of range: {b_idx}")

            beam_logical = [list(beam_logical[src]) for src in b_idx]

            for l_idx, l_kind in enumerate(cfg.layer_kinds):
                old_row = layers[l_idx]
                new_row: list[_BeamState] = []
                for dst_b, src_b in enumerate(b_idx):
                    src = old_row[src_b]
                    if (
                        cfg.unreordered_beam_history
                        and l_kind in (LayerKind.LINEAR_RECURRENT, LayerKind.MAMBA_SSM)
                    ):
                        rec_hist = [list(x) for x in old_row[dst_b].rec_history]
                    else:
                        rec_hist = [list(x) for x in src.rec_history]

                    if cfg.aliased_beam_storage:
                        # Genuinely alias mutable state buffers so subsequent writes corrupt sibling beams!
                        new_row.append(
                            _BeamState(
                                kv_lineage=src.kv_lineage,
                                conv_window=src.conv_window,
                                conv_history=src.conv_history,
                                rec_lineage=src.rec_lineage,
                                rec_history=rec_hist,
                                reported_len=src.reported_len,
                                storage_id=src.storage_id,
                            )
                        )
                    else:
                        sid = next_storage_id
                        next_storage_id += 1
                        new_row.append(
                            _BeamState(
                                kv_lineage=list(src.kv_lineage),
                                conv_window=list(src.conv_window),
                                conv_history=[list(x) for x in src.conv_history],
                                rec_lineage=list(src.rec_lineage),
                                rec_history=rec_hist,
                                reported_len=src.reported_len,
                                storage_id=sid,
                            )
                        )
                layers[l_idx] = new_row

                seen_sids: dict[int, int] = {}
                for b, st in enumerate(new_row):
                    if st.storage_id in seen_sids:
                        _add(
                            ShearFinding(
                                step_idx=step_idx,
                                layer_idx=l_idx,
                                beam_idx=b,
                                cause=ShearCause.BEAM_STORAGE_ALIAS,
                                expected="disjoint mutable state storage per beam",
                                observed=f"beam {b} aliases beam {seen_sids[st.storage_id]} (storage_id={st.storage_id})",
                                detail=(
                                    f"Layer {l_idx}: REORDER_BEAMS({b_idx}) left beam {b} aliasing "
                                    f"beam {seen_sids[st.storage_id]}'s mutable cache storage."
                                ),
                            )
                        )
                    else:
                        seen_sids[st.storage_id] = b

        elif op.kind == CacheOpKind.RESET:
            effective_ops += 1
            for b in range(cfg.num_beams):
                beam_logical[b] = []
            for l_idx in range(n_layers):
                for b in range(cfg.num_beams):
                    layers[l_idx][b] = _BeamState(storage_id=next_storage_id)
                    next_storage_id += 1

        # --- Post-step invariant verification across ALL layers and ALL beams ---
        for b in range(cfg.num_beams):
            exp_lin = tuple(beam_logical[b])
            exp_h = len(exp_lin)
            exp_conv = exp_lin[-conv_slots:] if conv_slots > 0 else ()

            for l_idx, l_kind in enumerate(cfg.layer_kinds):
                st = layers[l_idx][b]
                if l_kind == LayerKind.FULL_ATTENTION:
                    if tuple(st.kv_lineage) != exp_lin:
                        _add(
                            ShearFinding(
                                step_idx=step_idx,
                                layer_idx=l_idx,
                                beam_idx=b,
                                cause=ShearCause.HYBRID_HORIZON_SHEAR,
                                expected=f"kv_horizon={exp_h}",
                                observed=f"kv_horizon={len(st.kv_lineage)}",
                                detail=f"Layer {l_idx} beam {b}: KV lineage diverged from accepted prefix.",
                            )
                        )
                    if st.reported_len != exp_h:
                        _add(
                            ShearFinding(
                                step_idx=step_idx,
                                layer_idx=l_idx,
                                beam_idx=b,
                                cause=ShearCause.REPORTED_LENGTH_LIE,
                                expected=f"reported_len={exp_h}",
                                observed=f"reported_len={st.reported_len}",
                                detail=f"Layer {l_idx} beam {b}: KV reported_len={st.reported_len} != {exp_h}.",
                            )
                        )
                elif l_kind == LayerKind.SLIDING_ATTENTION:
                    # Faithful sliding window holds a suffix of exp_lin with len <= sliding_window
                    win = cfg.sliding_window
                    valid_len = win is None or len(st.kv_lineage) <= win
                    if not (valid_len and _is_suffix(st.kv_lineage, exp_lin)):
                        _add(
                            ShearFinding(
                                step_idx=step_idx,
                                layer_idx=l_idx,
                                beam_idx=b,
                                cause=ShearCause.SLIDING_WINDOW_MISMATCH,
                                expected=f"suffix of exp_lin with len <= {win}",
                                observed=f"kv_lineage len={len(st.kv_lineage)}",
                                detail=f"Layer {l_idx} beam {b}: sliding-window KV lineage is not a valid suffix of accepted prefix.",
                            )
                        )
                    if st.reported_len != exp_h:
                        _add(
                            ShearFinding(
                                step_idx=step_idx,
                                layer_idx=l_idx,
                                beam_idx=b,
                                cause=ShearCause.REPORTED_LENGTH_LIE,
                                expected=f"reported_len={exp_h}",
                                observed=f"reported_len={st.reported_len}",
                                detail=f"Layer {l_idx} beam {b}: sliding-window reported_len={st.reported_len} != {exp_h}.",
                            )
                        )
                else:
                    obs_rec_lin = tuple(st.rec_lineage)
                    obs_rec_h = len(obs_rec_lin)
                    obs_conv = tuple(st.conv_window)

                    # 1. Check Conv1d window provenance
                    if obs_conv != exp_conv and 0 not in obs_conv:
                        _add(
                            ShearFinding(
                                step_idx=step_idx,
                                layer_idx=l_idx,
                                beam_idx=b,
                                cause=ShearCause.CONV_PROVENANCE_MISMATCH,
                                expected=f"conv_window={exp_conv}",
                                observed=f"conv_window={obs_conv}",
                                detail=f"Layer {l_idx} beam {b}: Conv1d window does not match last {conv_slots} active tokens.",
                            )
                        )

                    # 2. Latent history audit: EVERY retained snapshot MUST be a prefix of exp_lin!
                    # Catches unreordered `recurrent_states_history` immediately on REORDER_BEAMS!
                    for hist_snap in st.rec_history:
                        if not _is_prefix(hist_snap, exp_lin):
                            _add(
                                ShearFinding(
                                    step_idx=step_idx,
                                    layer_idx=l_idx,
                                    beam_idx=b,
                                    cause=ShearCause.BEAM_HISTORY_UNREORDERED,
                                    expected=f"all retained history snapshots prefixes of beam {b} lineage",
                                    observed=f"foreign-beam snapshot ending {hist_snap[-1] if hist_snap else None}",
                                    detail=(
                                        f"Layer {l_idx} beam {b}: recurrent_states_history contains a "
                                        "snapshot belonging to a different beam (latent graft on next crop)."
                                    ),
                                )
                            )
                            break

                    # 3. Check live recurrent state lineage & horizon
                    if obs_rec_lin != exp_lin:
                        has_foreign_tokens = not _is_prefix(obs_rec_lin, exp_lin)
                        if has_foreign_tokens:
                            _add(
                                ShearFinding(
                                    step_idx=step_idx,
                                    layer_idx=l_idx,
                                    beam_idx=b,
                                    cause=ShearCause.BEAM_HISTORY_UNREORDERED,
                                    expected=f"beam lineage ending {exp_lin[-1] if exp_lin else None}",
                                    observed=f"grafted lineage ending {obs_rec_lin[-1] if obs_rec_lin else None}",
                                    detail=(
                                        f"Layer {l_idx} beam {b}: restored recurrent state belongs to a "
                                        "DIFFERENT beam (stale unreordered recurrent_states_history)!"
                                    ),
                                )
                            )
                        if obs_rec_h != exp_h:
                            _add(
                                ShearFinding(
                                    step_idx=step_idx,
                                    layer_idx=l_idx,
                                    beam_idx=b,
                                    cause=ShearCause.HYBRID_HORIZON_SHEAR,
                                    expected=f"recurrent_horizon={exp_h}",
                                    observed=f"recurrent_horizon={obs_rec_h} (shear={obs_rec_h - exp_h:+d} tokens)",
                                    detail=(
                                        f"Layer {l_idx} beam {b}: recurrent state is at t={obs_rec_h} "
                                        f"while accepted KV horizon is t={exp_h} (time-shear = {obs_rec_h - exp_h:+d} tokens)."
                                    ),
                                )
                            )
                            if obs_conv == exp_conv and conv_slots > 0:
                                _add(
                                    ShearFinding(
                                        step_idx=step_idx,
                                        layer_idx=l_idx,
                                        beam_idx=b,
                                        cause=ShearCause.CONV_RECURRENT_INTRA_SHEAR,
                                        expected=f"conv_horizon == recurrent_horizon == {exp_h}",
                                        observed=f"conv_horizon={exp_h}, recurrent_horizon={obs_rec_h}",
                                        detail=(
                                            f"Layer {l_idx} beam {b}: intra-layer shear — Conv1d window is at "
                                            f"t={exp_h} while recurrent state in the SAME layer is at t={obs_rec_h}."
                                        ),
                                    )
                                )
                            if st.reported_len == exp_h:
                                _add(
                                    ShearFinding(
                                        step_idx=step_idx,
                                        layer_idx=l_idx,
                                        beam_idx=b,
                                        cause=ShearCause.REPORTED_LENGTH_LIE,
                                        expected=f"reported_len == recurrent_horizon == {exp_h}",
                                        observed=f"get_seq_length()={st.reported_len} while recurrent_horizon={obs_rec_h}",
                                        detail=(
                                            f"Layer {l_idx} beam {b}: get_seq_length() reports {st.reported_len} "
                                            f"even though recurrent state is sheared to t={obs_rec_h}."
                                        ),
                                    )
                                )

    if effective_ops == 0:
        return (
            Verdict.UNKNOWN,
            [ShearCause.EMPTY_SCHEDULE],
            [],
            [],
        )

    substates: list[SubstateHorizon] = []
    for l_idx, l_kind in enumerate(cfg.layer_kinds):
        for b in range(cfg.num_beams):
            st = layers[l_idx][b]
            exp_lin = tuple(beam_logical[b])
            is_lin = l_kind in (LayerKind.LINEAR_RECURRENT, LayerKind.MAMBA_SSM)
            exp_conv = exp_lin[-conv_slots:] if conv_slots > 0 else ()
            conv_h = len(exp_lin) if (is_lin and tuple(st.conv_window) == exp_conv) else None
            substates.append(
                SubstateHorizon(
                    layer_idx=l_idx,
                    layer_kind=l_kind,
                    beam_idx=b,
                    expected_horizon=len(exp_lin),
                    expected_lineage=exp_lin,
                    kv_horizon=len(st.kv_lineage) if not is_lin else None,
                    kv_lineage=tuple(st.kv_lineage) if not is_lin else None,
                    conv_horizon=conv_h,
                    conv_window=tuple(st.conv_window) if is_lin else None,
                    recurrent_horizon=len(st.rec_lineage) if is_lin else None,
                    recurrent_lineage=tuple(st.rec_lineage) if is_lin else None,
                    reported_seq_length=st.reported_len,
                    storage_id=st.storage_id,
                )
            )

    sorted_causes = sorted(causes_seen, key=lambda c: c.value)
    if contract_violated:
        # Caller broke declared padding contract -> CONTRACT_VIOLATION takes precedence
        return (
            Verdict.CONTRACT_VIOLATION,
            [ShearCause.PADDING_CONTRACT_VIOLATION],
            [f for f in findings if f.cause == ShearCause.PADDING_CONTRACT_VIOLATION],
            substates,
        )
    if sorted_causes:
        return Verdict.COUNTEREXAMPLE, sorted_causes, findings, substates
    return Verdict.PROVEN, [], findings, substates


def _compositions(n: int) -> list[list[int]]:
    """Generate all integer compositions of n >= 1 (e.g. 3 -> [3], [2,1], [1,2], [1,1,1])."""
    if n == 0:
        return [[]]
    out: list[list[int]] = []
    for first in range(1, n + 1):
        for rest in _compositions(n - first):
            out.append([first, *rest])
    return out


def enumerate_rollback_schedules(
    *,
    prefix_len: int = 3,
    max_added_tokens: int = 5,
    config: HybridCacheConfig | None = None,
) -> BoundedSweepSummary:
    """Exhaustively verify all multi-step chunk partitions & crop depths up to `max_added_tokens`."""
    if prefix_len < 1:
        raise ValueError(f"prefix_len must be >= 1, got {prefix_len}")
    if max_added_tokens < 1:
        raise ValueError(f"max_added_tokens must be >= 1, got {max_added_tokens}")

    cfg = config if config is not None else HybridCacheConfig()
    t0 = time.perf_counter()
    total = 0
    passed = 0
    failed = 0
    first_ce: list[CacheOp] = []
    all_causes: set[ShearCause] = set()

    for added in range(1, max_added_tokens + 1):
        for parts in _compositions(added):
            for crop_k in range(0, added + 1):
                sched: list[CacheOp] = [CacheOp(kind=CacheOpKind.PREFILL, num_tokens=prefix_len)]
                for p in parts:
                    sched.append(
                        CacheOp(
                            kind=CacheOpKind.DECODE if p == 1 else CacheOpKind.CHUNK_STEP,
                            num_tokens=p,
                        )
                    )
                if crop_k > 0:
                    sched.append(CacheOp(kind=CacheOpKind.CROP, crop_delta=-crop_k))

                total += 1
                verdict, causes, _, _ = simulate_hybrid_schedule(sched, cfg)
                if verdict == Verdict.PROVEN:
                    passed += 1
                else:
                    failed += 1
                    all_causes.update(causes)
                    if not first_ce:
                        first_ce = sched

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return BoundedSweepSummary(
        verdict=Verdict.COUNTEREXAMPLE if failed > 0 else Verdict.BOUNDED,
        total_schedules=total,
        passing_schedules=passed,
        failing_schedules=failed,
        first_counterexample=first_ce,
        causes=sorted(all_causes, key=lambda c: c.value),
        elapsed_ms=round(elapsed_ms, 2),
    )
