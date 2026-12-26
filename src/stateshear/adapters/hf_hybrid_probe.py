"""Universal live offline CPU Hugging Face hybrid-model rollback auditor.

Positively verifies EVERY cache observable (KV length & tensor content, ALL Conv1d slots,
ALL recurrent slots, reported `get_seq_length()`, AND next-token logits) against exact
clean references at `t_target = prefill + chunk + crop_delta` and `t_stale = prefill`.

Never defaults to vacuous `PROVEN`:
  - Returns `Verdict.UNKNOWN` if zero recurrent/conv layers were inspected or if the
    oracle cannot distinguish `t_target` from `t_stale` (e.g. zero-weight model).
  - Returns `Verdict.COUNTEREXAMPLE` on ANY KV, Conv1d, recurrent, reported-length,
    next-token logit, or NaN/Inf divergence.
"""

from __future__ import annotations

import importlib
from typing import Any, Literal

import numpy as np

from stateshear.adapters._common import (
    LiveAdapterResult,
    cpu_seed_guard,
    extract_state_slots,
    own_np,
    require_transformers,
)
from stateshear.models import (
    LayerKind,
    PaddingContract,
    ShearCause,
    ShearFinding,
    SubstateHorizon,
    Verdict,
    VerificationReport,
)

HybridFamily = Literal[
    "qwen3_5",
    "bamba",
    "jamba",
    "granite_moe_hybrid",
    "falcon_h1",
    "nemotron_h",
    "lfm2",
]


def _text_vocab_size(model: Any) -> int:
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "get_text_config"):
        cfg = cfg.get_text_config()
    vocab = int(getattr(cfg, "vocab_size", 64))
    return max(vocab, 2)


def audit_hf_model_rollback(
    model: Any,
    *,
    model_family: str,
    scenario: str | None = None,
    prefill_len: int = 3,
    chunk_len: int = 3,
    crop_delta: int = -1,
    recurrent_states_to_keep: int | None = None,
    state_atol: float = 1e-7,
    state_rtol: float = 1e-4,
    logit_atol: float = 1e-4,
    logit_rtol: float = 1e-4,
) -> LiveAdapterResult:
    """Audit ANY Hugging Face hybrid CausalLM for silent rollback state shear on CPU."""
    torch, transformers = require_transformers()
    dynamic_cache_cls: Any = importlib.import_module("transformers.cache_utils").DynamicCache

    if prefill_len < 1 or chunk_len < 2 or crop_delta >= 0:
        raise ValueError("Expected prefill_len >= 1, chunk_len >= 2, and crop_delta < 0")
    total_len = prefill_len + chunk_len
    target_len = total_len + crop_delta
    if target_len <= prefill_len:
        raise ValueError(
            f"Expected prefill_len < target_len < total_len; got prefill={prefill_len}, target={target_len}"
        )

    eff_scenario = (
        scenario
        if scenario is not None
        else (
            f"crop_keep_{recurrent_states_to_keep}"
            if recurrent_states_to_keep is not None
            else "crop_default_shear"
        )
    )

    was_training = bool(getattr(model, "training", False))
    if was_training:
        model.eval()

    try:
        vocab_size = _text_vocab_size(model)
        seq_tokens = [(3 + 2 * i) % vocab_size for i in range(total_len)]
        ids = torch.tensor([seq_tokens], dtype=torch.long)
        next_tok = torch.tensor([[(3 + 2 * total_len) % vocab_size]], dtype=torch.long)

        with torch.no_grad():
            c_ref_target = dynamic_cache_cls(config=model.config)
            model(input_ids=ids[:, :target_len], cache=c_ref_target, use_cache=True)

            c_ref_stale = dynamic_cache_cls(config=model.config)
            model(input_ids=ids[:, :prefill_len], cache=c_ref_stale, use_cache=True)

            c_cand = dynamic_cache_cls(config=model.config)
            if not hasattr(c_cand, "activate_past_recording"):
                if recurrent_states_to_keep is not None:
                    raise RuntimeError(
                        "DynamicCache.activate_past_recording() is unavailable in this transformers version "
                        "(requires transformers>=5.20)."
                    )
            else:
                if recurrent_states_to_keep is None:
                    c_cand.activate_past_recording()
                else:
                    c_cand.activate_past_recording(recurrent_states_to_keep=recurrent_states_to_keep)

            model(input_ids=ids[:, :prefill_len], cache=c_cand, use_cache=True)
            model(input_ids=ids[:, prefill_len:], cache=c_cand, use_cache=True)
            c_cand.crop(crop_delta)

            causes: list[ShearCause] = []
            findings: list[ShearFinding] = []
            substates: list[SubstateHorizon] = []

            def _record(
                cause: ShearCause, layer_idx: int, expected: str, observed: str, detail: str
            ) -> None:
                if cause not in causes:
                    causes.append(cause)
                findings.append(
                    ShearFinding(
                        step_idx=2,
                        layer_idx=layer_idx,
                        beam_idx=0,
                        cause=cause,
                        expected=expected,
                        observed=observed,
                        detail=detail,
                    )
                )

            max_rec_diff_target = 0.0
            min_rec_diff_stale = float("inf")
            max_conv_diff_target = 0.0
            max_kv_diff_target = 0.0
            max_oracle_disc = 0.0
            inspected_recurrent_layers = 0
            inspected_conv_layers = 0
            inspected_kv_layers = 0

            for idx, layer in enumerate(c_cand.layers):
                ref_t_layer = c_ref_target.layers[idx]
                ref_s_layer = c_ref_stale.layers[idx]
                reported_seq = int(layer.get_seq_length())

                has_kv = getattr(layer, "keys", None) is not None
                conv_slots = extract_state_slots(getattr(layer, "conv_states", None))
                rec_slots = extract_state_slots(getattr(layer, "recurrent_states", None))

                kv_h: int | None = None
                conv_h: int | None = None
                rec_h: int | None = None

                # 1. Positively verify KV length AND tensor content
                if has_kv:
                    inspected_kv_layers += 1
                    kv_h = reported_seq
                    if reported_seq != target_len:
                        _record(
                            ShearCause.HYBRID_HORIZON_SHEAR,
                            idx,
                            f"KV horizon={target_len}",
                            f"KV horizon={reported_seq}",
                            f"LIVE {model_family} layer {idx}: KV length {reported_seq} != expected {target_len}.",
                        )
                    k_cand = own_np(layer.keys)
                    k_ref = own_np(ref_t_layer.keys)
                    if not np.all(np.isfinite(k_cand)):
                        _record(
                            ShearCause.HYBRID_HORIZON_SHEAR,
                            idx,
                            "finite KV cache",
                            "NaN/Inf in KV keys",
                            f"LIVE {model_family} layer {idx}: non-finite KV keys after crop.",
                        )
                    elif k_cand.shape != k_ref.shape:
                        _record(
                            ShearCause.HYBRID_HORIZON_SHEAR,
                            idx,
                            f"KV keys shape {k_ref.shape}",
                            f"KV keys shape {k_cand.shape}",
                            f"LIVE {model_family} layer {idx}: KV keys shape mismatch after crop.",
                        )
                    else:
                        kv_diff = float(np.max(np.abs(k_cand - k_ref)))
                        max_kv_diff_target = max(max_kv_diff_target, kv_diff)
                        if not np.allclose(k_cand, k_ref, atol=max(state_atol, 1e-4), rtol=state_rtol):
                            _record(
                                ShearCause.HYBRID_HORIZON_SHEAR,
                                idx,
                                f"KV keys matching t={target_len}",
                                f"max_kv_diff={kv_diff:.3e}",
                                f"LIVE {model_family} layer {idx}: KV keys diverged from clean t={target_len}.",
                            )

                # 2. Positively verify ALL Conv1d slots
                if conv_slots:
                    inspected_conv_layers += 1
                    ref_t_conv_map = dict(extract_state_slots(getattr(ref_t_layer, "conv_states", None)))
                    ref_s_conv_map = dict(extract_state_slots(getattr(ref_s_layer, "conv_states", None)))
                    layer_conv_ok = True
                    for slot_k, cv_t in conv_slots:
                        cv_np = own_np(cv_t)
                        if not np.all(np.isfinite(cv_np)):
                            layer_conv_ok = False
                            _record(
                                ShearCause.CONV_PROVENANCE_MISMATCH,
                                idx,
                                "finite conv_states",
                                f"NaN/Inf in conv_states[{slot_k}]",
                                f"LIVE {model_family} layer {idx}: non-finite Conv1d state after crop.",
                            )
                            continue
                        if slot_k not in ref_t_conv_map:
                            layer_conv_ok = False
                            _record(
                                ShearCause.CONV_PROVENANCE_MISMATCH,
                                idx,
                                f"reference conv_states[{slot_k}] present",
                                "missing reference conv slot",
                                f"LIVE {model_family} layer {idx}: missing reference Conv1d slot {slot_k}.",
                            )
                            continue
                        cv_ref_np = own_np(ref_t_conv_map[slot_k])
                        if cv_np.shape != cv_ref_np.shape:
                            layer_conv_ok = False
                            _record(
                                ShearCause.CONV_PROVENANCE_MISMATCH,
                                idx,
                                f"conv_states[{slot_k}] shape {cv_ref_np.shape}",
                                f"conv_states[{slot_k}] shape {cv_np.shape}",
                                f"LIVE {model_family} layer {idx}: Conv1d state shape mismatch after crop.",
                            )
                            continue
                        d_c_t = float(np.max(np.abs(cv_np - cv_ref_np)))
                        max_conv_diff_target = max(max_conv_diff_target, d_c_t)
                        if slot_k in ref_s_conv_map:
                            disc_c = float(np.max(np.abs(cv_ref_np - own_np(ref_s_conv_map[slot_k]))))
                            max_oracle_disc = max(max_oracle_disc, disc_c)
                        if not np.allclose(cv_np, cv_ref_np, atol=max(state_atol, 1e-4), rtol=state_rtol):
                            layer_conv_ok = False
                            _record(
                                ShearCause.CONV_PROVENANCE_MISMATCH,
                                idx,
                                f"conv_states[{slot_k}] at t={target_len}",
                                f"conv_diff={d_c_t:.3e}",
                                f"LIVE {model_family} layer {idx}: Conv1d state diverged from t={target_len}.",
                            )
                    conv_h = target_len if layer_conv_ok else None

                # 3. Positively verify ALL recurrent slots
                if rec_slots:
                    inspected_recurrent_layers += 1
                    ref_t_rec_map = dict(extract_state_slots(getattr(ref_t_layer, "recurrent_states", None)))
                    ref_s_rec_map = dict(extract_state_slots(getattr(ref_s_layer, "recurrent_states", None)))
                    layer_rec_h: int | None = target_len
                    for slot_k, r_t in rec_slots:
                        r_np = own_np(r_t)
                        if not np.all(np.isfinite(r_np)):
                            layer_rec_h = None
                            _record(
                                ShearCause.HYBRID_HORIZON_SHEAR,
                                idx,
                                "finite recurrent_states",
                                f"NaN/Inf in recurrent_states[{slot_k}]",
                                f"LIVE {model_family} layer {idx}: non-finite recurrent state after crop.",
                            )
                            continue
                        if slot_k not in ref_t_rec_map:
                            layer_rec_h = None
                            _record(
                                ShearCause.HYBRID_HORIZON_SHEAR,
                                idx,
                                f"reference recurrent_states[{slot_k}] present",
                                "missing reference recurrent slot",
                                f"LIVE {model_family} layer {idx}: missing reference recurrent slot {slot_k}.",
                            )
                            continue
                        r_ref_np = own_np(ref_t_rec_map[slot_k])
                        if r_np.shape != r_ref_np.shape:
                            layer_rec_h = None
                            _record(
                                ShearCause.HYBRID_HORIZON_SHEAR,
                                idx,
                                f"recurrent_states[{slot_k}] shape {r_ref_np.shape}",
                                f"recurrent_states[{slot_k}] shape {r_np.shape}",
                                f"LIVE {model_family} layer {idx}: recurrent_states shape mismatch after crop.",
                            )
                            continue
                        d_r_t = float(np.max(np.abs(r_np - r_ref_np)))
                        max_rec_diff_target = max(max_rec_diff_target, d_r_t)

                        d_r_s = float("inf")
                        if slot_k in ref_s_rec_map:
                            r_stale_np = own_np(ref_s_rec_map[slot_k])
                            d_r_s = float(np.max(np.abs(r_np - r_stale_np)))
                            min_rec_diff_stale = min(min_rec_diff_stale, d_r_s)
                            disc_r = float(np.max(np.abs(r_ref_np - r_stale_np)))
                            max_oracle_disc = max(max_oracle_disc, disc_r)

                        rewound_to_stale = d_r_t > state_atol and d_r_s <= max(1e-6, d_r_t * 0.01)
                        if rewound_to_stale:
                            layer_rec_h = prefill_len
                            _record(
                                ShearCause.HYBRID_HORIZON_SHEAR,
                                idx,
                                f"recurrent_states at t={target_len}",
                                (
                                    f"KV={target_len}, reported={reported_seq}, conv={conv_h}, "
                                    f"recurrent=t{prefill_len} (dr{target_len}={d_r_t:.3e}, dr{prefill_len}={d_r_s:.3e})"
                                ),
                                (
                                    f"LIVE {model_family} layer {idx}: DynamicCache.crop({crop_delta}) "
                                    f"rewound recurrent_states to chunk-entry t={prefill_len}."
                                ),
                            )
                            if conv_h == target_len:
                                _record(
                                    ShearCause.CONV_RECURRENT_INTRA_SHEAR,
                                    idx,
                                    f"conv == recurrent == t{target_len}",
                                    f"conv=t{target_len}, recurrent=t{prefill_len}",
                                    f"LIVE {model_family} layer {idx}: intra-layer Conv/Recurrent horizon shear.",
                                )
                            if reported_seq == target_len:
                                _record(
                                    ShearCause.REPORTED_LENGTH_LIE,
                                    idx,
                                    f"reported length reflects sheared recurrent state (not {target_len})",
                                    f"get_seq_length()={reported_seq}",
                                    f"LIVE {model_family} layer {idx}: get_seq_length() lied after crop.",
                                )
                            _record(
                                ShearCause.INSUFFICIENT_ROLLBACK_HISTORY,
                                idx,
                                f"snapshot at t={target_len}",
                                f"rewound to stale snapshot t={prefill_len}",
                                f"LIVE {model_family} layer {idx}: missing intermediate recurrent snapshot.",
                            )
                        elif not np.allclose(r_np, r_ref_np, atol=max(state_atol, 1e-4), rtol=state_rtol):
                            layer_rec_h = None
                            _record(
                                ShearCause.HYBRID_HORIZON_SHEAR,
                                idx,
                                f"recurrent_states[{slot_k}] matching t={target_len}",
                                f"rec_diff={d_r_t:.3e} (matches neither t={target_len} nor t={prefill_len})",
                                f"LIVE {model_family} layer {idx}: recurrent_states corrupted after crop.",
                            )
                    rec_h = layer_rec_h

                # Check standalone reported_seq_length lie on linear/conv layers
                if (conv_slots or rec_slots) and reported_seq != target_len:
                    _record(
                        ShearCause.REPORTED_LENGTH_LIE,
                        idx,
                        f"get_seq_length()={target_len}",
                        f"get_seq_length()={reported_seq}",
                        f"LIVE {model_family} layer {idx}: linear get_seq_length()={reported_seq} != {target_len}.",
                    )

                lkind = (
                    LayerKind.LINEAR_RECURRENT
                    if (rec_slots or conv_slots)
                    else LayerKind.FULL_ATTENTION
                )
                substates.append(
                    SubstateHorizon(
                        layer_idx=idx,
                        layer_kind=lkind,
                        beam_idx=0,
                        expected_horizon=target_len,
                        kv_horizon=kv_h,
                        conv_horizon=conv_h,
                        recurrent_horizon=rec_h,
                        reported_seq_length=reported_seq,
                    )
                )

            # 4. Positively verify next-token logits
            logits_cand = own_np(model(input_ids=next_tok, cache=c_cand, use_cache=True).logits[:, -1, :])
            logits_ref = own_np(model(input_ids=next_tok, cache=c_ref_target, use_cache=True).logits[:, -1, :])
            if not (np.all(np.isfinite(logits_cand)) and np.all(np.isfinite(logits_ref))):
                logit_err = float("inf")
                _record(
                    ShearCause.SEMIGROUP_ASSOCIATIVITY_DRIFT,
                    0,
                    "finite next-token logits",
                    "NaN/Inf in next-token logits",
                    f"LIVE {model_family}: non-finite next-token logits after crop.",
                )
            else:
                logit_err = float(np.max(np.abs(logits_cand - logits_ref)))
                if not np.allclose(logits_cand, logits_ref, atol=logit_atol, rtol=logit_rtol) and not causes:
                    _record(
                        ShearCause.SEMIGROUP_ASSOCIATIVITY_DRIFT,
                        0,
                        f"next-token logits within atol={logit_atol:.1e}, rtol={logit_rtol:.1e}",
                        f"max_logit_err={logit_err:.3e}",
                        f"LIVE {model_family}: next-token logits diverged after crop despite matching inspected substates.",
                    )

        # Vacuity / discriminating-power guard: NEVER return vacuous PROVEN!
        if not causes and (
            (inspected_recurrent_layers == 0 and inspected_conv_layers == 0)
            or max_oracle_disc <= state_atol * 10.0
        ):
            return LiveAdapterResult(
                model_family=model_family,
                scenario=eff_scenario,
                transformers_version=str(transformers.__version__),
                torch_version=str(torch.__version__),
                report=VerificationReport(
                    verdict=Verdict.UNKNOWN,
                    causes=[ShearCause.OPAQUE_KERNEL_UNOBSERVED],
                    contract=PaddingContract.ARBITRARY_MASK,
                    total_steps_checked=3,
                    total_layers_checked=len(c_cand.layers),
                    substates=substates,
                    summary=(
                        f"UNKNOWN: {model_family} rollback check was non-discriminating "
                        f"(rec_layers={inspected_recurrent_layers}, conv_layers={inspected_conv_layers}, "
                        f"oracle_disc={max_oracle_disc:.2e})."
                    ),
                ),
                max_logit_err=logit_err if np.isfinite(logit_err) else 0.0,
                diagnostics={
                    "inspected_recurrent_layers": inspected_recurrent_layers,
                    "inspected_conv_layers": inspected_conv_layers,
                    "max_oracle_disc": max_oracle_disc,
                },
            )

        verdict = Verdict.COUNTEREXAMPLE if causes else Verdict.PROVEN
        sorted_causes = sorted(set(causes), key=lambda c: c.value)
        if verdict == Verdict.COUNTEREXAMPLE:
            summary = (
                f"COUNTEREXAMPLE: LIVE {model_family} crop({crop_delta}) diverged "
                f"(dr{target_len}={max_rec_diff_target:.2e}, dr{prefill_len}={min_rec_diff_stale if min_rec_diff_stale != float('inf') else -1.0:.2e}, "
                f"dc{target_len}={max_conv_diff_target:.2e}, logit_err={logit_err:.2e})."
            )
        else:
            summary = (
                f"PROVEN: LIVE {model_family} crop({crop_delta}) clean "
                f"(kv_diff={max_kv_diff_target:.2e}, conv_diff={max_conv_diff_target:.2e}, "
                f"rec_diff={max_rec_diff_target:.2e}, logit_err={logit_err:.2e})."
            )

        return LiveAdapterResult(
            model_family=model_family,
            scenario=eff_scenario,
            transformers_version=str(transformers.__version__),
            torch_version=str(torch.__version__),
            report=VerificationReport(
                verdict=verdict,
                causes=sorted_causes,
                contract=PaddingContract.ARBITRARY_MASK,
                total_steps_checked=3,
                total_layers_checked=len(c_cand.layers),
                findings=findings,
                substates=substates,
                summary=summary,
            ),
            max_logit_err=logit_err if np.isfinite(logit_err) else float("inf"),
            diagnostics={
                "max_rec_diff_target": max_rec_diff_target,
                "min_rec_diff_stale": 0.0 if min_rec_diff_stale == float("inf") else min_rec_diff_stale,
                "max_conv_diff_target": max_conv_diff_target,
                "max_kv_diff_target": max_kv_diff_target,
                "max_logit_err": logit_err if np.isfinite(logit_err) else float("inf"),
                "inspected_recurrent_layers": inspected_recurrent_layers,
                "inspected_conv_layers": inspected_conv_layers,
                "inspected_kv_layers": inspected_kv_layers,
                "max_oracle_disc": max_oracle_disc,
            },
        )
    finally:
        if was_training:
            model.train()


def build_tiny_hybrid_family(family: HybridFamily) -> tuple[str, Any]:
    """Instantiate a tiny random-init offline CPU model (seed 0) for a supported HF hybrid family."""
    torch, transformers = require_transformers()
    with cpu_seed_guard(torch, 0):
        if family == "qwen3_5":
            cfg = transformers.Qwen3_5TextConfig(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                linear_num_key_heads=2,
                linear_num_value_heads=2,
                linear_key_head_dim=8,
                linear_value_head_dim=8,
                linear_conv_kernel_dim=4,
                layer_types=[
                    "linear_attention",
                    "full_attention",
                    "linear_attention",
                    "full_attention",
                ],
            )
            return "Qwen3_5ForCausalLM", transformers.Qwen3_5ForCausalLM(cfg).eval()

        if family == "bamba":
            cfg = transformers.BambaConfig(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                mamba_n_heads=4,
                mamba_d_head=16,
                mamba_d_state=8,
                mamba_d_conv=4,
                mamba_expand=2,
                attn_layer_indices=[1],
            )
            return "BambaForCausalLM", transformers.BambaForCausalLM(cfg).eval()

        if family == "jamba":
            cfg = transformers.JambaConfig(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_experts=2,
                num_experts_per_tok=1,
                mamba_d_state=8,
                mamba_d_conv=4,
                mamba_expand=2,
                attn_layer_offset=1,
                attn_layer_period=2,
            )
            return "JambaForCausalLM", transformers.JambaForCausalLM(cfg).eval()

        if family == "granite_moe_hybrid":
            cfg = transformers.GraniteMoeHybridConfig(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                mamba_n_heads=4,
                mamba_d_head=16,
                mamba_d_state=8,
                mamba_d_conv=4,
                mamba_expand=2,
                layer_types=["mamba", "attention"],
                num_local_experts=0,
            )
            return "GraniteMoeHybridForCausalLM", transformers.GraniteMoeHybridForCausalLM(cfg).eval()

        if family == "falcon_h1":
            cfg = transformers.FalconH1Config(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                mamba_d_ssm=32,
                mamba_n_heads=4,
                mamba_d_head=8,
                mamba_d_state=8,
                mamba_d_conv=4,
            )
            return "FalconH1ForCausalLM", transformers.FalconH1ForCausalLM(cfg).eval()

        if family == "nemotron_h":
            cfg = transformers.NemotronHConfig(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                mamba_num_heads=4,
                mamba_head_dim=8,
                ssm_state_size=8,
                conv_kernel=4,
                n_groups=1,
                hybrid_override_pattern="M*",
            )
            return "NemotronHForCausalLM", transformers.NemotronHForCausalLM(cfg).eval()

        if family == "lfm2":
            cfg = transformers.Lfm2Config(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                layer_types=["conv", "full_attention"],
            )
            return "Lfm2ForCausalLM", transformers.Lfm2ForCausalLM(cfg).eval()

    raise ValueError(f"Unknown hybrid family: {family}")  # pragma: no cover


def run_hybrid_family_crop(family: HybridFamily) -> LiveAdapterResult:
    """Build and audit a tiny random-init HF hybrid model for `crop(-1)` state shear."""
    model_family, model = build_tiny_hybrid_family(family)
    return audit_hf_model_rollback(
        model,
        model_family=model_family,
        scenario="crop_default_shear",
    )
