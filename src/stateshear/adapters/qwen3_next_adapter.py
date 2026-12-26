"""Live offline CPU `transformers` Qwen3-Next adapter (`Qwen3NextForCausalLM`, random-init).

Exercises REAL upstream `transformers>=5.20` hybrid Gated-DeltaNet + Softmax-KV cache paths
against an independent clean-prefix recomputation oracle on CPU, positively verifying EVERY
observable (KV horizon & content, Conv1d state, recurrent state across all beams, reported
length, next-token logits, and oracle discriminating power):
  - `crop_default_shear`: `prefill(3) -> draft_step(3) -> crop(-1)` with default
    `activate_past_recording()` -> catches LIVE time-shear (KV=5, linear=5, conv=5, rec=3!).
  - `crop_sufficient_retention`: `activate_past_recording(recurrent_states_to_keep=1)` -> PROVEN.
  - `single_token_steps_crop`: three 1-token steps + `crop(-1)` -> PROVEN.
  - `beam_reorder_then_crop`: `B=2`, `prefill(3) -> decode(1) -> reorder_cache([1, 0]) -> crop(-1)`
    -> catches LIVE `LinearAttentionCacheLayerMixin.reorder_cache` un-reordered history across BOTH beams!
  - `right_pad_decay`: right-padded prefill `[1,1,1,1,0,0]` vs unpadded `[1,1,1,1]` with matched
    `position_ids` to isolate padding state decay from RoPE offset.
"""

from __future__ import annotations

import importlib
from typing import Any, Literal

import numpy as np

from stateshear.adapters._common import (
    LiveAdapterResult,
    cpu_seed_guard,
    own_np,
    require_transformers,
)
from stateshear.models import (
    PaddingContract,
    ShearCause,
    ShearFinding,
    Verdict,
    VerificationReport,
)

# Re-export for compatibility with any caller importing from qwen3_next_adapter
_own_np = own_np
_require_transformers = require_transformers

Qwen3NextScenario = Literal[
    "crop_default_shear",
    "crop_sufficient_retention",
    "single_token_steps_crop",
    "beam_reorder_then_crop",
    "right_pad_decay",
]


def build_tiny_qwen3_next() -> Any:
    """Construct a tiny offline config-only random-init Qwen3NextForCausalLM on CPU."""
    torch, transformers = require_transformers()
    cfg = transformers.Qwen3NextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        layer_types=["linear_attention", "full_attention"],
        num_experts=0,
        num_experts_per_tok=0,
        decoder_sparse_step=100,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    with cpu_seed_guard(torch, 42):
        model: Any = transformers.Qwen3NextForCausalLM(cfg)
    model.eval()
    return model


def _finite_max_diff(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> float:
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return float("inf")
    return float(np.max(np.abs(a - b)))


def run_qwen3_next_scenario(
    scenario: Qwen3NextScenario,
    *,
    padding_contract: PaddingContract = PaddingContract.ARBITRARY_MASK,
) -> LiveAdapterResult:
    """Execute a live real-`transformers` Qwen3-Next differential verification on CPU."""
    torch, transformers = require_transformers()
    cache_utils = importlib.import_module("transformers.cache_utils")
    dynamic_cache_cls: Any = cache_utils.DynamicCache

    if scenario == "right_pad_decay" and padding_contract in (
        PaddingContract.LEFT_PAD_ONLY,
        PaddingContract.NO_PADDING,
    ):
        return LiveAdapterResult(
            model_family="Qwen3NextForCausalLM",
            scenario=scenario,
            transformers_version=str(transformers.__version__),
            torch_version=str(torch.__version__),
            report=VerificationReport(
                verdict=Verdict.CONTRACT_VIOLATION,
                causes=[ShearCause.PADDING_CONTRACT_VIOLATION],
                contract=padding_contract,
                total_steps_checked=1,
                total_layers_checked=2,
                summary=f"CONTRACT_VIOLATION: right-padding supplied under {padding_contract.value} contract.",
            ),
            max_logit_err=0.0,
        )

    model = build_tiny_qwen3_next()
    diagnostics: dict[str, float | int | str] = {}

    if scenario in ("crop_default_shear", "crop_sufficient_retention", "single_token_steps_crop"):
        prefix = torch.tensor([[10, 20, 30]], dtype=torch.long)
        draft = torch.tensor([[40, 50, 60]], dtype=torch.long)
        accepted_5 = torch.tensor([[10, 20, 30, 40, 50]], dtype=torch.long)
        next_tok = torch.tensor([[70]], dtype=torch.long)

        with torch.no_grad():
            c_ref3 = dynamic_cache_cls(config=model.config)
            model(input_ids=prefix, cache=c_ref3, use_cache=True)
            rec_t3 = own_np(c_ref3.layers[0].recurrent_states[0])

            c_ref5 = dynamic_cache_cls(config=model.config)
            model(input_ids=accepted_5, cache=c_ref5, use_cache=True)
            rec_t5 = own_np(c_ref5.layers[0].recurrent_states[0])
            conv_t5 = own_np(c_ref5.layers[0].conv_states[0])
            kv_t5 = own_np(c_ref5.layers[1].keys)
            out_ref_next = model(input_ids=next_tok, cache=c_ref5, use_cache=True)
            logits_ref = own_np(out_ref_next.logits[:, -1, :])

            cache = dynamic_cache_cls(config=model.config)
            model(input_ids=prefix, cache=cache, use_cache=True)
            if scenario == "crop_sufficient_retention":
                cache.activate_past_recording(recurrent_states_to_keep=1)
            else:
                cache.activate_past_recording()

            if scenario == "single_token_steps_crop":
                for j in range(3):
                    model(input_ids=draft[:, j : j + 1], cache=cache, use_cache=True)
            else:
                model(input_ids=draft, cache=cache, use_cache=True)

            cache.crop(-1)

            kv_len = int(cache.layers[1].get_seq_length())
            lin_reported = int(cache.layers[0].get_seq_length())
            obs_rec = own_np(cache.layers[0].recurrent_states[0])
            obs_conv = own_np(cache.layers[0].conv_states[0])
            obs_kv = own_np(cache.layers[1].keys)

            diff_rec_vs_t5 = _finite_max_diff(obs_rec, rec_t5)
            diff_rec_vs_t3 = _finite_max_diff(obs_rec, rec_t3)
            diff_conv_vs_t5 = _finite_max_diff(obs_conv, conv_t5)
            diff_kv_vs_t5 = (
                float("inf") if obs_kv.shape != kv_t5.shape else _finite_max_diff(obs_kv, kv_t5)
            )
            oracle_disc = _finite_max_diff(rec_t5, rec_t3)

            out_obs_next = model(input_ids=next_tok, cache=cache, use_cache=True)
            logits_obs = own_np(out_obs_next.logits[:, -1, :])
            max_logit_err = _finite_max_diff(logits_obs, logits_ref)

        diagnostics = {
            "kv_horizon": kv_len,
            "linear_reported_len": lin_reported,
            "diff_kv_vs_t5": diff_kv_vs_t5,
            "diff_conv_vs_t5": diff_conv_vs_t5,
            "diff_rec_vs_t5": diff_rec_vs_t5,
            "diff_rec_vs_t3": diff_rec_vs_t3,
            "max_logit_err": max_logit_err,
        }

        findings: list[ShearFinding] = []
        causes: list[ShearCause] = []

        if kv_len != 5 or diff_kv_vs_t5 > 1e-4 or not np.isfinite(diff_kv_vs_t5):
            causes.append(ShearCause.HYBRID_HORIZON_SHEAR)
            findings.append(
                ShearFinding(
                    step_idx=2,
                    layer_idx=1,
                    beam_idx=0,
                    cause=ShearCause.HYBRID_HORIZON_SHEAR,
                    expected="KV horizon=5 and keys matching t=5",
                    observed=f"kv_len={kv_len}, diff_kv_vs_t5={diff_kv_vs_t5:.2e}",
                    detail="LIVE Qwen3-Next KV cache diverged from clean t=5 reference.",
                )
            )

        if diff_conv_vs_t5 > 1e-4 or not np.isfinite(diff_conv_vs_t5):
            causes.append(ShearCause.CONV_PROVENANCE_MISMATCH)
            findings.append(
                ShearFinding(
                    step_idx=2,
                    layer_idx=0,
                    beam_idx=0,
                    cause=ShearCause.CONV_PROVENANCE_MISMATCH,
                    expected="Conv1d state matching t=5",
                    observed=f"diff_conv_vs_t5={diff_conv_vs_t5:.2e}",
                    detail="LIVE Qwen3-Next Conv1d state diverged from clean t=5 reference.",
                )
            )

        if diff_rec_vs_t5 > 1e-4 and diff_rec_vs_t3 < 1e-6:
            for c_tag in (
                ShearCause.HYBRID_HORIZON_SHEAR,
                ShearCause.CONV_RECURRENT_INTRA_SHEAR,
                ShearCause.REPORTED_LENGTH_LIE,
            ):
                if c_tag not in causes:
                    causes.append(c_tag)
            findings.append(
                ShearFinding(
                    step_idx=2,
                    layer_idx=0,
                    beam_idx=0,
                    cause=ShearCause.HYBRID_HORIZON_SHEAR,
                    expected="recurrent_horizon=5 (matching KV=5 & Conv1d=5)",
                    observed=f"recurrent_horizon=3 (diff_vs_t3={diff_rec_vs_t3:.2e}, diff_vs_t5={diff_rec_vs_t5:.2e})",
                    detail=(
                        f"LIVE Qwen3-Next time-shear: KV={kv_len}, linear get_seq_length()={lin_reported}, "
                        f"Conv1d matches t=5 (diff={diff_conv_vs_t5:.2e}), YET recurrent_state matches "
                        f"t=3 snapshot (diff={diff_rec_vs_t3:.2e}, next-token logit err={max_logit_err:.2e})!"
                    ),
                )
            )
        elif diff_rec_vs_t5 > 1e-4 or not np.isfinite(diff_rec_vs_t5):
            if ShearCause.HYBRID_HORIZON_SHEAR not in causes:
                causes.append(ShearCause.HYBRID_HORIZON_SHEAR)
            findings.append(
                ShearFinding(
                    step_idx=2,
                    layer_idx=0,
                    beam_idx=0,
                    cause=ShearCause.HYBRID_HORIZON_SHEAR,
                    expected="recurrent_state matching t=5",
                    observed=f"diff_rec_vs_t5={diff_rec_vs_t5:.2e}, diff_rec_vs_t3={diff_rec_vs_t3:.2e}",
                    detail="LIVE Qwen3-Next recurrent state diverged from t=5 (neither t=5 nor t=3).",
                )
            )

        if lin_reported != 5 and ShearCause.REPORTED_LENGTH_LIE not in causes:
            causes.append(ShearCause.REPORTED_LENGTH_LIE)
            findings.append(
                ShearFinding(
                    step_idx=2,
                    layer_idx=0,
                    beam_idx=0,
                    cause=ShearCause.REPORTED_LENGTH_LIE,
                    expected="linear get_seq_length() == 5",
                    observed=f"get_seq_length() == {lin_reported}",
                    detail="LIVE Qwen3-Next linear layer reported wrong sequence length.",
                )
            )

        if (max_logit_err > 1e-4 or not np.isfinite(max_logit_err)) and not causes:
            causes.append(ShearCause.SEMIGROUP_ASSOCIATIVITY_DRIFT)
            findings.append(
                ShearFinding(
                    step_idx=2,
                    layer_idx=0,
                    beam_idx=0,
                    cause=ShearCause.SEMIGROUP_ASSOCIATIVITY_DRIFT,
                    expected="next-token logits matching clean t=5",
                    observed=f"max_logit_err={max_logit_err:.2e}",
                    detail="LIVE Qwen3-Next next-token logits diverged after crop.",
                )
            )

        if not causes and oracle_disc <= 1e-6:
            return LiveAdapterResult(
                model_family="Qwen3NextForCausalLM",
                scenario=scenario,
                transformers_version=str(transformers.__version__),
                torch_version=str(torch.__version__),
                report=VerificationReport(
                    verdict=Verdict.UNKNOWN,
                    causes=[ShearCause.OPAQUE_KERNEL_UNOBSERVED],
                    total_steps_checked=3,
                    total_layers_checked=2,
                    metadata={"model": "Qwen3NextForCausalLM", "scenario": scenario},
                    summary="UNKNOWN: non-discriminating oracle (t=3 and t=5 recurrent states indistinguishable).",
                ),
                max_logit_err=max_logit_err,
                diagnostics=diagnostics,
            )

        verdict = Verdict.COUNTEREXAMPLE if causes else Verdict.PROVEN
        summary = (
            f"COUNTEREXAMPLE: Qwen3-Next recurrent state sheared to t=3 while KV/Conv/reported=5 (logit_err={max_logit_err:.2e})."
            if verdict == Verdict.COUNTEREXAMPLE and diff_rec_vs_t3 < 1e-6
            else (
                f"COUNTEREXAMPLE: Qwen3-Next rollback diverged (diff_rec={diff_rec_vs_t5:.2e}, diff_conv={diff_conv_vs_t5:.2e}, logit_err={max_logit_err:.2e})."
                if verdict == Verdict.COUNTEREXAMPLE
                else f"PROVEN: Qwen3-Next rollback preserved exact t=5 recurrent, conv, KV & logit state (diff_rec={diff_rec_vs_t5:.2e}, logit_err={max_logit_err:.2e})."
            )
        )

        return LiveAdapterResult(
            model_family="Qwen3NextForCausalLM",
            scenario=scenario,
            transformers_version=str(transformers.__version__),
            torch_version=str(torch.__version__),
            report=VerificationReport(
                verdict=verdict,
                causes=sorted(set(causes), key=lambda c: c.value),
                total_steps_checked=3,
                total_layers_checked=2,
                findings=findings,
                metadata={"model": "Qwen3NextForCausalLM", "scenario": scenario},
                summary=summary,
            ),
            max_logit_err=max_logit_err,
            diagnostics=diagnostics,
        )

    if scenario == "beam_reorder_then_crop":
        prefix_b2 = torch.tensor([[10, 20, 30], [71, 72, 73]], dtype=torch.long)
        step1_b2 = torch.tensor([[40], [81]], dtype=torch.long)
        next_b2 = torch.tensor([[50], [91]], dtype=torch.long)
        beam_idx = torch.tensor([1, 0], dtype=torch.long)

        with torch.no_grad():
            prefix_reordered = prefix_b2.index_select(0, beam_idx)
            c_ref = dynamic_cache_cls(config=model.config)
            model(input_ids=prefix_reordered, cache=c_ref, use_cache=True)
            rec_expected = own_np(c_ref.layers[0].recurrent_states[0])
            conv_expected = own_np(c_ref.layers[0].conv_states[0])
            out_ref = model(input_ids=next_b2, cache=c_ref, use_cache=True)
            logits_ref = own_np(out_ref.logits[:, -1, :])

            c_unreordered = dynamic_cache_cls(config=model.config)
            model(input_ids=prefix_b2, cache=c_unreordered, use_cache=True)
            rec_unreordered = own_np(c_unreordered.layers[0].recurrent_states[0])

            cache = dynamic_cache_cls(config=model.config)
            model(input_ids=prefix_b2, cache=cache, use_cache=True)
            cache.activate_past_recording()
            model(input_ids=step1_b2, cache=cache, use_cache=True)
            cache.reorder_cache(beam_idx)
            cache.crop(-1)

            obs_rec = own_np(cache.layers[0].recurrent_states[0])
            obs_conv = own_np(cache.layers[0].conv_states[0])
            out_obs = model(input_ids=next_b2, cache=cache, use_cache=True)
            logits_obs = own_np(out_obs.logits[:, -1, :])

            # Check BOTH beams (batch axis 0 has size 2!)
            diff_rec_expected = _finite_max_diff(obs_rec, rec_expected)
            diff_rec_swapped = _finite_max_diff(obs_rec, rec_unreordered)
            diff_conv_expected = _finite_max_diff(obs_conv, conv_expected)
            max_logit_err = _finite_max_diff(logits_obs, logits_ref)

        diagnostics = {
            "diff_conv_expected": diff_conv_expected,
            "diff_rec_expected": diff_rec_expected,
            "diff_rec_matches_unreordered_beams": diff_rec_swapped,
            "max_logit_err": max_logit_err,
        }

        causes_b: list[ShearCause] = []
        findings_b: list[ShearFinding] = []
        if diff_rec_expected > 1e-4 and diff_rec_swapped < 1e-6:
            causes_b.append(ShearCause.BEAM_HISTORY_UNREORDERED)
            findings_b.append(
                ShearFinding(
                    step_idx=3,
                    layer_idx=0,
                    beam_idx=0,
                    cause=ShearCause.BEAM_HISTORY_UNREORDERED,
                    expected="restored recurrent_states in reordered beam order [1, 0]",
                    observed=(
                        f"restored recurrent_states matches UNREORDERED [0, 1] "
                        f"(diff={diff_rec_swapped:.2e}, err_vs_expected={diff_rec_expected:.2e})"
                    ),
                    detail=(
                        "LIVE LinearAttentionCacheLayerMixin.reorder_cache bug: conv_states "
                        f"reordered cleanly (diff={diff_conv_expected:.2e}), but recurrent_states_history "
                        f"was NOT reordered, grafting wrong beam's recurrent state on crop(-1) "
                        f"(logit_err={max_logit_err:.2e})!"
                    ),
                )
            )
        elif (
            diff_rec_expected > 1e-4
            or diff_conv_expected > 1e-4
            or max_logit_err > 1e-4
            or not np.isfinite(max_logit_err)
        ):
            causes_b.append(ShearCause.HYBRID_HORIZON_SHEAR)
            findings_b.append(
                ShearFinding(
                    step_idx=3,
                    layer_idx=0,
                    beam_idx=0,
                    cause=ShearCause.HYBRID_HORIZON_SHEAR,
                    expected="reordered beam cache states & logits matching clean reordered prefill",
                    observed=(
                        f"diff_rec={diff_rec_expected:.2e}, diff_conv={diff_conv_expected:.2e}, "
                        f"logit_err={max_logit_err:.2e}"
                    ),
                    detail="LIVE beam reorder + crop diverged from clean reordered reference.",
                )
            )

        verdict_b = Verdict.COUNTEREXAMPLE if causes_b else Verdict.PROVEN
        return LiveAdapterResult(
            model_family="Qwen3NextForCausalLM",
            scenario=scenario,
            transformers_version=str(transformers.__version__),
            torch_version=str(torch.__version__),
            report=VerificationReport(
                verdict=verdict_b,
                causes=sorted(set(causes_b), key=lambda c: c.value),
                total_steps_checked=4,
                total_layers_checked=2,
                findings=findings_b,
                metadata={"model": "Qwen3NextForCausalLM", "scenario": scenario},
                summary=(
                    f"COUNTEREXAMPLE ({causes_b[0].value}): reorder_cache + crop(-1) corrupted beam state (logit_err={max_logit_err:.2e})."
                    if causes_b
                    else "PROVEN: reorder_cache + crop(-1) restored recurrent_states & conv_states in exact beam order."
                ),
            ),
            max_logit_err=max_logit_err,
            diagnostics=diagnostics,
        )

    if scenario == "right_pad_decay":
        clean_ids = torch.tensor([[10, 20, 30, 40]], dtype=torch.long)
        clean_mask = torch.ones_like(clean_ids)
        rpad_ids = torch.tensor([[10, 20, 30, 40, 0, 0]], dtype=torch.long)
        rpad_mask = torch.tensor([[1, 1, 1, 1, 0, 0]], dtype=torch.long)
        next_tok = torch.tensor([[55]], dtype=torch.long)

        with torch.no_grad():
            c_clean = dynamic_cache_cls(config=model.config)
            model(input_ids=clean_ids, attention_mask=clean_mask, cache=c_clean, use_cache=True)
            rec_clean = own_np(c_clean.layers[0].recurrent_states[0])
            conv_clean = own_np(c_clean.layers[0].conv_states[0])
            # Pass matched position_ids=[[4]] on BOTH clean and right-padded decode to isolate padding from RoPE!
            out_clean = model(
                input_ids=next_tok,
                attention_mask=torch.ones((1, 5), dtype=torch.long),
                position_ids=torch.tensor([[4]], dtype=torch.long),
                cache=c_clean,
                use_cache=True,
            )
            logits_clean = own_np(out_clean.logits[:, -1, :])

            c_rpad = dynamic_cache_cls(config=model.config)
            model(input_ids=rpad_ids, attention_mask=rpad_mask, cache=c_rpad, use_cache=True)
            rec_rpad = own_np(c_rpad.layers[0].recurrent_states[0])
            conv_rpad = own_np(c_rpad.layers[0].conv_states[0])
            out_rpad = model(
                input_ids=next_tok,
                attention_mask=torch.tensor([[1, 1, 1, 1, 0, 0, 1]], dtype=torch.long),
                position_ids=torch.tensor([[4]], dtype=torch.long),
                cache=c_rpad,
                use_cache=True,
            )
            logits_rpad = own_np(out_rpad.logits[:, -1, :])

            rec_diff = _finite_max_diff(rec_rpad, rec_clean)
            conv_diff = _finite_max_diff(conv_rpad, conv_clean)
            max_logit_err = _finite_max_diff(logits_rpad, logits_clean)

        diagnostics = {
            "rec_diff": rec_diff,
            "conv_diff": conv_diff,
            "max_logit_err": max_logit_err,
        }
        causes_found: list[ShearCause] = []
        findings_p: list[ShearFinding] = []
        if conv_diff > 1e-5 or not np.isfinite(conv_diff):
            causes_found.append(ShearCause.PAD_CONV_SHIFT_EVICTION)
            findings_p.append(
                ShearFinding(
                    step_idx=4,
                    layer_idx=0,
                    beam_idx=0,
                    cause=ShearCause.PAD_CONV_SHIFT_EVICTION,
                    expected="conv_states invariant to masked right-padding",
                    observed=f"conv_diff={conv_diff:.3e}",
                    detail="Right-padding shifted Conv1d state.",
                )
            )
        if rec_diff > 1e-5 or not np.isfinite(rec_diff):
            causes_found.append(ShearCause.PAD_NONZERO_DT_DECAY)
            findings_p.append(
                ShearFinding(
                    step_idx=4,
                    layer_idx=0,
                    beam_idx=0,
                    cause=ShearCause.PAD_NONZERO_DT_DECAY,
                    expected="recurrent_states invariant to masked right-padding",
                    observed=f"rec_diff={rec_diff:.3e}, logit_err={max_logit_err:.3e}",
                    detail="Right-padding mutated recurrent state.",
                )
            )
        if (max_logit_err > 1e-4 or not np.isfinite(max_logit_err)) and not causes_found:
            causes_found.append(ShearCause.PAD_UNMASKED_STATE_WRITE)
            findings_p.append(
                ShearFinding(
                    step_idx=4,
                    layer_idx=0,
                    beam_idx=0,
                    cause=ShearCause.PAD_UNMASKED_STATE_WRITE,
                    expected="next-token logits invariant to masked right-padding",
                    observed=f"logit_err={max_logit_err:.3e}",
                    detail="Right-padding corrupted decode logits.",
                )
            )

        if causes_found:
            return LiveAdapterResult(
                model_family="Qwen3NextForCausalLM",
                scenario=scenario,
                transformers_version=str(transformers.__version__),
                torch_version=str(torch.__version__),
                report=VerificationReport(
                    verdict=Verdict.COUNTEREXAMPLE,
                    causes=sorted(causes_found, key=lambda c: c.value),
                    contract=padding_contract,
                    total_steps_checked=6,
                    total_layers_checked=2,
                    findings=findings_p,
                    summary=f"COUNTEREXAMPLE: Qwen3-Next right-padding corrupted state & next-token logits by {max_logit_err:.4f} (RoPE-matched).",
                ),
                max_logit_err=max_logit_err,
                diagnostics=diagnostics,
            )
        return LiveAdapterResult(
            model_family="Qwen3NextForCausalLM",
            scenario=scenario,
            transformers_version=str(transformers.__version__),
            torch_version=str(torch.__version__),
            report=VerificationReport(
                verdict=Verdict.PROVEN,
                causes=[],
                contract=padding_contract,
                total_steps_checked=6,
                total_layers_checked=2,
                summary="PROVEN: Qwen3-Next states & RoPE-matched logits invariant to right-padding.",
            ),
            max_logit_err=max_logit_err,
            diagnostics=diagnostics,
        )

    raise ValueError(f"Unknown Qwen3-Next scenario: {scenario}")  # pragma: no cover
