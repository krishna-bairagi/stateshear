"""Fixpoint Zeller ddmin minimizer & standalone zero-`stateshear` reproducer generator.

Guarantees:
  - True fixpoint 1-minimality (re-runs ddmin op deletion after binary-search token shrinking
    until neither op deletion nor token/crop shrinking can reduce the schedule further!)
  - Exact cause-set preservation (`target_causes <= observed_causes`, never silently dropping
    causes!)
  - Faithful standalone reproducer (`python -I -S -O` compatible, ZERO `stateshear` imports!)
    implementing the exact Engine-1 semantics for ALL config flags (`layer_kinds`,
    `conv_kernel_size`, `sliding_window`, `recurrent_states_to_keep`, `unreordered_beam_history`,
    `aliased_beam_storage`, `right_pad_corrupts_conv`, `left_pad_corrupts_conv`,
    `padding_contract`), checking `set(EXPECTED_CAUSES).issubset(observed_causes)`, exiting
    `1` on exact reproduction, `0` on clean, and `2` on unexpected runtime error!
"""

from __future__ import annotations

import json
from collections.abc import Callable

from stateshear.horizon.automaton import HybridCacheConfig, simulate_hybrid_schedule
from stateshear.models import (
    CacheOp,
    CacheOpKind,
    MinimizationResult,
    ShearCause,
    Verdict,
)


def _ddmin_list(items: list[CacheOp], predicate: Callable[[list[CacheOp]], bool]) -> list[CacheOp]:
    """Classic Zeller ddmin loop returning a 1-minimal failing sublist."""
    cur = list(items)
    n = 2
    while len(cur) >= 2:
        chunk_size = max(1, len(cur) // n)
        reduced = False

        # 1. Try single chunks
        for start in range(0, len(cur), chunk_size):
            cand = cur[start : start + chunk_size]
            if cand and len(cand) < len(cur) and predicate(cand):
                cur = cand
                n = 2
                reduced = True
                break
        if reduced:
            continue

        # 2. Try complements (removing one chunk)
        for start in range(0, len(cur), chunk_size):
            cand = cur[:start] + cur[start + chunk_size :]
            if cand and len(cand) < len(cur) and predicate(cand):
                cur = cand
                n = max(n - 1, 2)
                reduced = True
                break
        if reduced:
            continue

        if n >= len(cur):
            break
        n = min(len(cur), n * 2)
    return cur


def generate_standalone_schedule_reproducer(
    schedule: list[CacheOp],
    config: HybridCacheConfig,
    expected_causes: list[ShearCause],
) -> str:
    """Emit a self-contained pure-Python reproducer script with ZERO `stateshear` imports.

    Survives `python -I -S -O`, reproduces ALL supported Engine-1 fault classes, enforces
    exact `set(EXPECTED_CAUSES).issubset(observed_causes)`, and exits:
      - `1` when EVERY expected cause is reproduced
      - `0` when the expected causes do NOT trigger
      - `2` on unexpected script/config error
    """
    ops_json = json.dumps([op.model_dump(mode="json") for op in schedule], indent=2)
    cfg_json = json.dumps(
        {
            "layer_kinds": [lk.value for lk in config.layer_kinds],
            "conv_kernel_size": config.conv_kernel_size,
            "num_beams": config.num_beams,
            "sliding_window": config.sliding_window,
            "recurrent_states_to_keep": config.recurrent_states_to_keep,
            "unreordered_beam_history": config.unreordered_beam_history,
            "aliased_beam_storage": config.aliased_beam_storage,
            "right_pad_corrupts_conv": config.right_pad_corrupts_conv,
            "left_pad_corrupts_conv": config.left_pad_corrupts_conv,
            "padding_contract": config.padding_contract.value,
        },
        indent=2,
    )
    causes_json = json.dumps([c.value for c in expected_causes])

    return f'''#!/usr/bin/env python3
"""Standalone stateshear counterexample reproducer (zero external dependencies).

Run with: python3 -I -S -O reproducer.py
Exits 1 if EVERY expected shear cause reproduces, 0 if clean, 2 on error.
"""

from __future__ import annotations

import json
import sys

SCHEDULE = json.loads({ops_json!r})
CONFIG = json.loads({cfg_json!r})
EXPECTED_CAUSES = set(json.loads({causes_json!r}))


def _classify_padding_side(mask: list[int]) -> str:
    if not mask or all(v == 1 for v in mask):
        return "none"
    if all(v == 0 for v in mask):
        return "all_zero"
    first_one = mask.index(1)
    last_one = len(mask) - 1 - mask[::-1].index(1)
    if any(v == 0 for v in mask[first_one : last_one + 1]):
        return "interior"
    has_left = first_one > 0
    has_right = last_one < len(mask) - 1
    if has_left and has_right:
        return "both"
    return "left" if has_left else "right"


def _is_prefix(prefix: list[int], full: list[int]) -> bool:
    return len(prefix) <= len(full) and prefix == full[: len(prefix)]


def _is_suffix(suffix: list[int], full: list[int]) -> bool:
    return not suffix or (len(suffix) <= len(full) and suffix == full[-len(suffix) :])


def main() -> int:
    layer_kinds: list[str] = CONFIG["layer_kinds"]
    conv_slots = max(0, int(CONFIG["conv_kernel_size"]) - 1)
    num_beams = int(CONFIG["num_beams"])
    sliding_window = CONFIG["sliding_window"]
    keep = CONFIG["recurrent_states_to_keep"]
    unreordered = bool(CONFIG["unreordered_beam_history"])
    aliased = bool(CONFIG["aliased_beam_storage"])
    rpad_bad = bool(CONFIG["right_pad_corrupts_conv"])
    lpad_bad = bool(CONFIG["left_pad_corrupts_conv"])
    contract = CONFIG["padding_contract"]

    beam_logical: list[list[int]] = [[] for _ in range(num_beams)]
    beam_ctr = [1 for _ in range(num_beams)]
    next_sid = 1

    layers: list[list[dict[str, object]]] = []
    for _ in layer_kinds:
        row: list[dict[str, object]] = []
        for _ in range(num_beams):
            row.append({{
                "kv": [],
                "conv": [],
                "conv_hist": [],
                "rec": [],
                "rec_hist": [],
                "rep_len": 0,
                "sid": next_sid,
            }})
            next_sid += 1
        layers.append(row)

    observed_causes: set[str] = set()
    contract_violated = False

    for op in SCHEDULE:
        kind = op["kind"]
        if kind in ("prefill", "chunk_step", "decode"):
            n_tok = 1 if kind == "decode" else int(op["num_tokens"])
            if n_tok == 0:
                continue
            mask = list(op["attention_mask"]) if op.get("attention_mask") is not None else [1] * n_tok
            pad_side = _classify_padding_side(mask)
            if contract == "no_padding" and pad_side != "none":
                contract_violated = True
                observed_causes.add("PADDING_CONTRACT_VIOLATION")
                continue
            if contract == "left_pad_only" and pad_side in ("right", "both", "interior", "all_zero"):
                contract_violated = True
                observed_causes.add("PADDING_CONTRACT_VIOLATION")
                continue

            first_one = mask.index(1) if 1 in mask else n_tok
            last_one = (n_tok - 1 - mask[::-1].index(1)) if 1 in mask else -1

            new_toks: list[list[int]] = []
            for b in range(num_beams):
                toks: list[int] = []
                for bit in mask:
                    if bit == 1:
                        tid = (b + 1) * 1_000_000 + beam_ctr[b]
                        beam_ctr[b] += 1
                        toks.append(tid)
                        beam_logical[b].append(tid)
                new_toks.append(toks)

            for l_idx, lk in enumerate(layer_kinds):
                for b in range(num_beams):
                    st = layers[l_idx][b]
                    toks = new_toks[b]
                    active = len(toks)
                    if lk in ("full_attention", "sliding_attention"):
                        kv = st["kv"]
                        assert isinstance(kv, list)
                        kv.extend(toks)
                        if lk == "sliding_attention" and sliding_window is not None and len(kv) > sliding_window:
                            del kv[: len(kv) - sliding_window]
                        st["rep_len"] = int(st["rep_len"]) + active  # type: ignore[arg-type]
                    else:
                        rec = st["rec"]
                        rec_hist = st["rec_hist"]
                        conv = st["conv"]
                        conv_hist = st["conv_hist"]
                        if active > 0:
                            pre = list(rec)
                            if keep is None:
                                cur = list(pre)
                                for tid in toks:
                                    rec_hist.append(list(cur))
                                    cur.append(tid)
                            else:
                                rec_hist.append(list(pre))
                                if active > 1 and keep > 0:
                                    for off in range(max(1, active - keep), active):
                                        rec_hist.append(pre + toks[:off])
                            rec.extend(toks)

                        raw_stream: list[int] = []
                        tp = 0
                        for pi, bit in enumerate(mask):
                            if bit == 1:
                                raw_stream.append(toks[tp])
                                tp += 1
                            else:
                                is_all_zero = first_one == n_tok
                                is_left = pi < first_one and not is_all_zero
                                is_right_or_int = (pi > last_one or first_one < pi < last_one) and not is_all_zero
                                inject = (
                                    (is_all_zero and (lpad_bad or rpad_bad))
                                    or (is_left and lpad_bad)
                                    or (is_right_or_int and rpad_bad)
                                )
                                if inject and conv_slots > 0:
                                    raw_stream.append(0)
                        for val in raw_stream:
                            conv_hist.append(list(conv))
                            if conv_slots > 0:
                                conv.append(val)
                                if len(conv) > conv_slots:
                                    del conv[: len(conv) - conv_slots]
                            if val == 0 and conv_slots > 0:
                                observed_causes.add("PAD_CONV_SHIFT_EVICTION")
                        st["rep_len"] = int(st["rep_len"]) + active  # type: ignore[arg-type]

        elif kind == "crop":
            k_drop = -int(op["crop_delta"])
            if k_drop <= 0:
                continue
            for b in range(num_beams):
                beam_logical[b] = beam_logical[b][:-k_drop]
            for l_idx, lk in enumerate(layer_kinds):
                for b in range(num_beams):
                    st = layers[l_idx][b]
                    st["rep_len"] = max(0, int(st["rep_len"]) - k_drop)  # type: ignore[arg-type]
                    if lk in ("full_attention", "sliding_attention"):
                        kv = st["kv"]
                        if k_drop <= len(kv):
                            del kv[-k_drop:]
                        else:
                            if lk == "sliding_attention" and sliding_window is not None:
                                observed_causes.add("INSUFFICIENT_ROLLBACK_HISTORY")
                            kv.clear()
                    else:
                        conv = st["conv"]
                        conv_hist = st["conv_hist"]
                        if k_drop <= len(conv_hist):
                            conv[:] = conv_hist[-k_drop]
                            del conv_hist[-k_drop:]
                        else:
                            conv.clear()
                            conv_hist.clear()
                        rec = st["rec"]
                        rec_hist = st["rec_hist"]
                        if k_drop <= len(rec_hist):
                            rec[:] = rec_hist[-k_drop]
                            del rec_hist[-k_drop:]
                        else:
                            observed_causes.add("INSUFFICIENT_ROLLBACK_HISTORY")
                            rec.clear()
                            rec_hist.clear()

        elif kind == "reorder_beams":
            b_idx = list(op["beam_indices"])
            beam_logical = [list(beam_logical[src]) for src in b_idx]
            for l_idx, lk in enumerate(layer_kinds):
                old_row = layers[l_idx]
                new_row = []
                for dst_b, src_b in enumerate(b_idx):
                    src = old_row[src_b]
                    is_lin = lk in ("linear_recurrent", "mamba_ssm")
                    rh = [list(x) for x in old_row[dst_b]["rec_hist"]] if (unreordered and is_lin) else [list(x) for x in src["rec_hist"]]
                    if aliased:
                        new_row.append({{
                            "kv": src["kv"],
                            "conv": src["conv"],
                            "conv_hist": src["conv_hist"],
                            "rec": src["rec"],
                            "rec_hist": rh,
                            "rep_len": src["rep_len"],
                            "sid": src["sid"],
                        }})
                    else:
                        new_row.append({{
                            "kv": list(src["kv"]),
                            "conv": list(src["conv"]),
                            "conv_hist": [list(x) for x in src["conv_hist"]],
                            "rec": list(src["rec"]),
                            "rec_hist": rh,
                            "rep_len": src["rep_len"],
                            "sid": next_sid,
                        }})
                        next_sid += 1
                layers[l_idx] = new_row
                seen = set()
                for st in new_row:
                    if st["sid"] in seen:
                        observed_causes.add("BEAM_STORAGE_ALIAS")
                    seen.add(st["sid"])

        elif kind == "reset":
            beam_logical = [[] for _ in range(num_beams)]
            for l_idx in range(len(layer_kinds)):
                for b in range(num_beams):
                    layers[l_idx][b] = {{
                        "kv": [], "conv": [], "conv_hist": [], "rec": [], "rec_hist": [], "rep_len": 0, "sid": next_sid
                    }}
                    next_sid += 1

        # Post-step checks
        for b in range(num_beams):
            exp = beam_logical[b]
            exp_h = len(exp)
            exp_conv = exp[-conv_slots:] if conv_slots > 0 else []
            for l_idx, lk in enumerate(layer_kinds):
                st = layers[l_idx][b]
                if lk == "full_attention":
                    if st["kv"] != exp:
                        observed_causes.add("HYBRID_HORIZON_SHEAR")
                    if st["rep_len"] != exp_h:
                        observed_causes.add("REPORTED_LENGTH_LIE")
                elif lk == "sliding_attention":
                    if not ((sliding_window is None or len(st["kv"]) <= sliding_window) and _is_suffix(st["kv"], exp)):
                        observed_causes.add("SLIDING_WINDOW_MISMATCH")
                    if st["rep_len"] != exp_h:
                        observed_causes.add("REPORTED_LENGTH_LIE")
                else:
                    if st["conv"] != exp_conv and 0 not in st["conv"]:
                        observed_causes.add("CONV_PROVENANCE_MISMATCH")
                    for hsnap in st["rec_hist"]:
                        if not _is_prefix(hsnap, exp):
                            observed_causes.add("BEAM_HISTORY_UNREORDERED")
                            break
                    if st["rec"] != exp:
                        if not _is_prefix(st["rec"], exp):
                            observed_causes.add("BEAM_HISTORY_UNREORDERED")
                        if len(st["rec"]) != exp_h:
                            observed_causes.add("HYBRID_HORIZON_SHEAR")
                            if st["conv"] == exp_conv and conv_slots > 0:
                                observed_causes.add("CONV_RECURRENT_INTRA_SHEAR")
                            if st["rep_len"] == exp_h:
                                observed_causes.add("REPORTED_LENGTH_LIE")

    if contract_violated:
        observed_causes = {{"PADDING_CONTRACT_VIOLATION"}}

    if EXPECTED_CAUSES and EXPECTED_CAUSES.issubset(observed_causes):
        print(f"REPRODUCED STATESHEAR FAILURE: expected={{sorted(EXPECTED_CAUSES)}} observed={{sorted(observed_causes)}}")
        return 1
    print(f"DID NOT REPRODUCE expected={{sorted(EXPECTED_CAUSES)}} (observed={{sorted(observed_causes)}})")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"REPRODUCER ERROR: {{exc}}", file=sys.stderr)
        sys.exit(2)
'''


def minimize_failing_schedule(
    schedule: list[CacheOp],
    config: HybridCacheConfig | None = None,
    *,
    target_causes: list[ShearCause] | None = None,
) -> MinimizationResult:
    """Minimize a failing hybrid cache schedule to a fixpoint 1-minimal counterexample."""
    cfg = config if config is not None else HybridCacheConfig()
    init_verdict, init_causes, _, _ = simulate_hybrid_schedule(schedule, cfg)
    if init_verdict not in (Verdict.COUNTEREXAMPLE, Verdict.CONTRACT_VIOLATION):
        raise ValueError(
            f"Cannot minimize non-failing schedule (initial verdict={init_verdict.value})"
        )

    required = set(target_causes) if target_causes else set(init_causes)
    probes = 1

    def _preserves(cand: list[CacheOp]) -> bool:
        nonlocal probes
        probes += 1
        try:
            v, cs, _, _ = simulate_hybrid_schedule(cand, cfg)
        except ValueError:
            return False
        return v == init_verdict and required.issubset(set(cs))

    # Fixpoint loop: alternate Zeller ddmin op-deletion with binary-search token/crop shrinking
    cur = list(schedule)
    while True:
        prev = list(cur)
        cur = _ddmin_list(cur, _preserves)

        # Binary-search shrink num_tokens and crop_delta while preserving exact target causes
        for idx in range(len(cur)):
            op = cur[idx]
            if op.kind in (CacheOpKind.PREFILL, CacheOpKind.CHUNK_STEP) and op.attention_mask is None and op.num_tokens > 1:
                lo, hi = 1, op.num_tokens
                best = op.num_tokens
                while lo < hi:
                    mid = (lo + hi) // 2
                    cand_op = CacheOp(kind=op.kind, num_tokens=mid)
                    cand = [*cur[:idx], cand_op, *cur[idx + 1 :]]
                    if _preserves(cand):
                        best = mid
                        hi = mid
                    else:
                        lo = mid + 1
                if best < op.num_tokens:
                    cur[idx] = CacheOp(kind=op.kind, num_tokens=best)
            elif op.kind == CacheOpKind.CROP and op.crop_delta < -1:
                lo, hi = 1, -op.crop_delta
                best = -op.crop_delta
                while lo < hi:
                    mid = (lo + hi) // 2
                    cand_op = CacheOp(kind=CacheOpKind.CROP, crop_delta=-mid)
                    cand = [*cur[:idx], cand_op, *cur[idx + 1 :]]
                    if _preserves(cand):
                        best = mid
                        hi = mid
                    else:
                        lo = mid + 1
                if best < -op.crop_delta:
                    cur[idx] = CacheOp(kind=CacheOpKind.CROP, crop_delta=-best)

        if cur == prev:
            break

    _, final_causes, _, _ = simulate_hybrid_schedule(cur, cfg)
    repro = generate_standalone_schedule_reproducer(cur, cfg, final_causes)
    return MinimizationResult(
        original_ops=len(schedule),
        minimized_ops=len(cur),
        target_causes=sorted(required, key=lambda c: c.value),
        preserved_causes=final_causes,
        probes_executed=probes,
        minimized_schedule=cur,
        reproducer_code=repro,
    )
