"""Live offline CPU `transformers` Mamba-2 & Mamba-1 adapters (random-init, no hub downloads).

Exercises real `Mamba2ForCausalLM` and `MambaForCausalLM` on CPU across ALL layers using
unified `DynamicCache` to verify padding state-freeze invariance across `ARBITRARY_MASK`,
`LEFT_PAD_ONLY`, and `NO_PADDING`.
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
    PaddingContract,
    ShearCause,
    ShearFinding,
    Verdict,
    VerificationReport,
)

MambaScenario = Literal[
    "mamba2_unpadded_clean",
    "mamba2_right_pad_decay",
    "mamba1_left_pad_clean",
    "mamba1_right_pad_decay",
]


def build_tiny_mamba2() -> Any:
    torch, transformers = require_transformers()
    cfg = transformers.Mamba2Config(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        num_heads=4,
        head_dim=32,
        state_size=16,
        expand=2,
        n_groups=1,
        conv_kernel=4,
        chunk_size=8,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    with cpu_seed_guard(torch, 42):
        model: Any = transformers.Mamba2ForCausalLM(cfg)
    model.eval()
    return model


def build_tiny_mamba1() -> Any:
    torch, transformers = require_transformers()
    cfg = transformers.MambaConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        state_size=16,
        expand=2,
        conv_kernel=4,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    with cpu_seed_guard(torch, 42):
        model: Any = transformers.MambaForCausalLM(cfg)
    model.eval()
    return model


def _compare_all_mamba_layers(
    cache_a: Any,
    cache_b: Any,
) -> tuple[float, float, int]:
    """Return `(max_conv_diff, max_rec_diff, inspected_layers)` across ALL cache layers."""
    max_conv = 0.0
    max_rec = 0.0
    inspected = 0
    for la, lb in zip(cache_a.layers, cache_b.layers, strict=True):
        conv_a = dict(extract_state_slots(getattr(la, "conv_states", None)))
        conv_b = dict(extract_state_slots(getattr(lb, "conv_states", None)))
        rec_a = dict(extract_state_slots(getattr(la, "recurrent_states", None)))
        rec_b = dict(extract_state_slots(getattr(lb, "recurrent_states", None)))
        if conv_a or rec_a:
            inspected += 1
        for k, ta in conv_a.items():
            if k in conv_b:
                na, nb = own_np(ta), own_np(conv_b[k])
                if not (np.all(np.isfinite(na)) and np.all(np.isfinite(nb))):
                    max_conv = float("inf")
                else:
                    max_conv = max(max_conv, float(np.max(np.abs(na - nb))))
        for k, ta in rec_a.items():
            if k in rec_b:
                na, nb = own_np(ta), own_np(rec_b[k])
                if not (np.all(np.isfinite(na)) and np.all(np.isfinite(nb))):
                    max_rec = float("inf")
                else:
                    max_rec = max(max_rec, float(np.max(np.abs(na - nb))))
    return max_conv, max_rec, inspected


def _run_right_pad_decay(
    *,
    model: Any,
    model_family: str,
    scenario: str,
    padding_contract: PaddingContract,
    torch: Any,
    transformers: Any,
    dynamic_cache_cls: Any,
) -> LiveAdapterResult:
    if padding_contract in (PaddingContract.LEFT_PAD_ONLY, PaddingContract.NO_PADDING):
        return LiveAdapterResult(
            model_family=model_family,
            scenario=scenario,
            transformers_version=str(transformers.__version__),
            torch_version=str(torch.__version__),
            report=VerificationReport(
                verdict=Verdict.CONTRACT_VIOLATION,
                causes=[ShearCause.PADDING_CONTRACT_VIOLATION],
                contract=padding_contract,
                total_steps_checked=6,
                total_layers_checked=len(model.config.num_hidden_layers * [0])
                if hasattr(model.config, "num_hidden_layers")
                else 2,
                summary=f"CONTRACT_VIOLATION: right-padding supplied to {model_family} under {padding_contract.value} contract.",
            ),
            max_logit_err=0.0,
        )

    clean_ids = torch.tensor([[10, 20, 30, 40]], dtype=torch.long)
    rpad_ids = torch.tensor([[10, 20, 30, 40, 0, 0]], dtype=torch.long)
    rpad_mask = torch.tensor([[1, 1, 1, 1, 0, 0]], dtype=torch.long)
    next_tok = torch.tensor([[55]], dtype=torch.long)

    with torch.no_grad():
        c_clean = dynamic_cache_cls(config=model.config)
        model(
            input_ids=clean_ids,
            attention_mask=torch.ones_like(clean_ids),
            cache=c_clean,
            use_cache=True,
        )
        c_rpad = dynamic_cache_cls(config=model.config)
        model(
            input_ids=rpad_ids,
            attention_mask=rpad_mask,
            cache=c_rpad,
            use_cache=True,
        )
        conv_diff, ssm_diff, inspected = _compare_all_mamba_layers(c_clean, c_rpad)

        logits_clean = own_np(
            model(input_ids=next_tok, cache=c_clean, use_cache=True).logits[:, -1, :]
        )
        logits_rpad = own_np(
            model(input_ids=next_tok, cache=c_rpad, use_cache=True).logits[:, -1, :]
        )
        if not (np.all(np.isfinite(logits_clean)) and np.all(np.isfinite(logits_rpad))):
            err = float("inf")
        else:
            err = float(np.max(np.abs(logits_rpad - logits_clean)))

    if inspected == 0:
        return LiveAdapterResult(
            model_family=model_family,
            scenario=scenario,
            transformers_version=str(transformers.__version__),
            torch_version=str(torch.__version__),
            report=VerificationReport(
                verdict=Verdict.UNKNOWN,
                causes=[ShearCause.OPAQUE_KERNEL_UNOBSERVED],
                contract=padding_contract,
                summary=f"UNKNOWN: zero cache layers inspected for {model_family}.",
            ),
            max_logit_err=err if np.isfinite(err) else 0.0,
        )

    causes: list[ShearCause] = []
    findings: list[ShearFinding] = []
    if conv_diff > 1e-5 or not np.isfinite(conv_diff):
        causes.append(ShearCause.PAD_CONV_SHIFT_EVICTION)
        findings.append(
            ShearFinding(
                step_idx=4,
                layer_idx=0,
                beam_idx=0,
                cause=ShearCause.PAD_CONV_SHIFT_EVICTION,
                expected="conv_states frozen under right-padding",
                observed=f"conv_diff={conv_diff:.3e}",
                detail=f"LIVE {model_family} right-padding shifted Conv1d state across layers.",
            )
        )
    if ssm_diff > 1e-5 or not np.isfinite(ssm_diff):
        causes.append(ShearCause.PAD_NONZERO_DT_DECAY)
        findings.append(
            ShearFinding(
                step_idx=4,
                layer_idx=0,
                beam_idx=0,
                cause=ShearCause.PAD_NONZERO_DT_DECAY,
                expected="recurrent_states frozen under right-padding",
                observed=f"ssm_diff={ssm_diff:.3e}, logit_err={err:.4f}",
                detail=f"LIVE {model_family} right-padding mutated SSM recurrent state.",
            )
        )
    if (err > 1e-4 or not np.isfinite(err)) and not causes:
        causes.append(ShearCause.PAD_UNMASKED_STATE_WRITE)
        findings.append(
            ShearFinding(
                step_idx=4,
                layer_idx=0,
                beam_idx=0,
                cause=ShearCause.PAD_UNMASKED_STATE_WRITE,
                expected="next-token logits match unpadded decode",
                observed=f"logit_err={err:.4f}",
                detail=f"LIVE {model_family} right-padding corrupted decode logits.",
            )
        )

    verdict = Verdict.COUNTEREXAMPLE if causes else Verdict.PROVEN
    return LiveAdapterResult(
        model_family=model_family,
        scenario=scenario,
        transformers_version=str(transformers.__version__),
        torch_version=str(torch.__version__),
        report=VerificationReport(
            verdict=verdict,
            causes=sorted(causes, key=lambda c: c.value),
            contract=padding_contract,
            total_steps_checked=6,
            total_layers_checked=inspected,
            findings=findings,
            summary=(
                f"{verdict.value}: {model_family} right-padding decode logit error = {err:.4f} "
                f"(conv_diff={conv_diff:.3e}, ssm_diff={ssm_diff:.3e})."
            ),
        ),
        max_logit_err=err,
        diagnostics={"conv_diff": conv_diff, "ssm_diff": ssm_diff, "max_logit_err": err},
    )


def run_mamba_scenario(
    scenario: MambaScenario,
    *,
    padding_contract: PaddingContract = PaddingContract.ARBITRARY_MASK,
) -> LiveAdapterResult:
    """Execute a live offline CPU Mamba-2 or Mamba-1 differential padding test."""
    torch, transformers = require_transformers()
    dynamic_cache_cls: Any = importlib.import_module("transformers.cache_utils").DynamicCache

    clean_ids = torch.tensor([[10, 20, 30, 40]], dtype=torch.long)
    next_tok = torch.tensor([[55]], dtype=torch.long)
    full_5 = torch.cat([clean_ids, next_tok], dim=1)

    if scenario == "mamba2_unpadded_clean":
        model = build_tiny_mamba2()
        with torch.no_grad():
            ref_logits = own_np(model(input_ids=full_5, use_cache=False).logits[:, -1, :])
            cache = dynamic_cache_cls(config=model.config)
            model(input_ids=clean_ids, cache=cache, use_cache=True)
            obs_logits = own_np(
                model(input_ids=next_tok, cache=cache, use_cache=True).logits[:, -1, :]
            )
            err = (
                float("inf")
                if not (np.all(np.isfinite(obs_logits)) and np.all(np.isfinite(ref_logits)))
                else float(np.max(np.abs(obs_logits - ref_logits)))
            )
        verdict = Verdict.PROVEN if (np.isfinite(err) and err < 1e-4) else Verdict.COUNTEREXAMPLE
        return LiveAdapterResult(
            model_family="Mamba2ForCausalLM",
            scenario=scenario,
            transformers_version=str(transformers.__version__),
            torch_version=str(torch.__version__),
            report=VerificationReport(
                verdict=verdict,
                causes=[] if verdict == Verdict.PROVEN else [ShearCause.SEMIGROUP_ASSOCIATIVITY_DRIFT],
                contract=padding_contract,
                total_steps_checked=5,
                total_layers_checked=len(cache.layers),
                summary=f"{verdict.value}: Mamba-2 unpadded prefill+decode matches full forward (max_err={err:.2e}).",
            ),
            max_logit_err=err,
            diagnostics={"max_logit_err": err},
        )

    if scenario == "mamba2_right_pad_decay":
        if padding_contract in (PaddingContract.LEFT_PAD_ONLY, PaddingContract.NO_PADDING):
            return LiveAdapterResult(
                model_family="Mamba2ForCausalLM",
                scenario=scenario,
                transformers_version=str(transformers.__version__),
                torch_version=str(torch.__version__),
                report=VerificationReport(
                    verdict=Verdict.CONTRACT_VIOLATION,
                    causes=[ShearCause.PADDING_CONTRACT_VIOLATION],
                    contract=padding_contract,
                    total_steps_checked=6,
                    total_layers_checked=2,
                    summary=f"CONTRACT_VIOLATION: right-padding supplied to Mamba2ForCausalLM under {padding_contract.value} contract.",
                ),
                max_logit_err=0.0,
            )
        return _run_right_pad_decay(
            model=build_tiny_mamba2(),
            model_family="Mamba2ForCausalLM",
            scenario=scenario,
            padding_contract=padding_contract,
            torch=torch,
            transformers=transformers,
            dynamic_cache_cls=dynamic_cache_cls,
        )

    if scenario == "mamba1_right_pad_decay":
        if padding_contract in (PaddingContract.LEFT_PAD_ONLY, PaddingContract.NO_PADDING):
            return LiveAdapterResult(
                model_family="MambaForCausalLM",
                scenario=scenario,
                transformers_version=str(transformers.__version__),
                torch_version=str(torch.__version__),
                report=VerificationReport(
                    verdict=Verdict.CONTRACT_VIOLATION,
                    causes=[ShearCause.PADDING_CONTRACT_VIOLATION],
                    contract=padding_contract,
                    total_steps_checked=6,
                    total_layers_checked=2,
                    summary=f"CONTRACT_VIOLATION: right-padding supplied to MambaForCausalLM under {padding_contract.value} contract.",
                ),
                max_logit_err=0.0,
            )
        return _run_right_pad_decay(
            model=build_tiny_mamba1(),
            model_family="MambaForCausalLM",
            scenario=scenario,
            padding_contract=padding_contract,
            torch=torch,
            transformers=transformers,
            dynamic_cache_cls=dynamic_cache_cls,
        )

    if scenario == "mamba1_left_pad_clean":
        if padding_contract == PaddingContract.NO_PADDING:
            return LiveAdapterResult(
                model_family="MambaForCausalLM",
                scenario=scenario,
                transformers_version=str(transformers.__version__),
                torch_version=str(torch.__version__),
                report=VerificationReport(
                    verdict=Verdict.CONTRACT_VIOLATION,
                    causes=[ShearCause.PADDING_CONTRACT_VIOLATION],
                    contract=padding_contract,
                    total_steps_checked=6,
                    total_layers_checked=2,
                    summary="CONTRACT_VIOLATION: left-padding supplied to MambaForCausalLM under NO_PADDING contract.",
                ),
                max_logit_err=0.0,
            )
        model = build_tiny_mamba1()
        lpad_ids = torch.tensor([[0, 0, 10, 20, 30, 40]], dtype=torch.long)
        lpad_mask = torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.long)

        with torch.no_grad():
            c_clean = dynamic_cache_cls(config=model.config)
            model(
                input_ids=clean_ids,
                attention_mask=torch.ones_like(clean_ids),
                cache=c_clean,
                use_cache=True,
            )
            c_lpad = dynamic_cache_cls(config=model.config)
            model(
                input_ids=lpad_ids,
                attention_mask=lpad_mask,
                cache=c_lpad,
                use_cache=True,
            )
            conv_diff, ssm_diff, inspected = _compare_all_mamba_layers(c_clean, c_lpad)

            logits_clean = own_np(
                model(input_ids=next_tok, cache=c_clean, use_cache=True).logits[:, -1, :]
            )
            logits_lpad = own_np(
                model(input_ids=next_tok, cache=c_lpad, use_cache=True).logits[:, -1, :]
            )
            err = (
                float("inf")
                if not (np.all(np.isfinite(logits_clean)) and np.all(np.isfinite(logits_lpad)))
                else float(np.max(np.abs(logits_lpad - logits_clean)))
            )

        if inspected == 0:
            return LiveAdapterResult(
                model_family="MambaForCausalLM",
                scenario=scenario,
                transformers_version=str(transformers.__version__),
                torch_version=str(torch.__version__),
                report=VerificationReport(
                    verdict=Verdict.UNKNOWN,
                    causes=[ShearCause.OPAQUE_KERNEL_UNOBSERVED],
                    contract=padding_contract,
                    summary="UNKNOWN: zero cache layers inspected for MambaForCausalLM.",
                ),
                max_logit_err=0.0,
            )

        causes = (
            [ShearCause.PAD_UNMASKED_STATE_WRITE]
            if (conv_diff > 1e-5 or ssm_diff > 1e-5 or err > 1e-4 or not np.isfinite(err))
            else []
        )
        verdict = Verdict.COUNTEREXAMPLE if causes else Verdict.PROVEN
        return LiveAdapterResult(
            model_family="MambaForCausalLM",
            scenario=scenario,
            transformers_version=str(transformers.__version__),
            torch_version=str(torch.__version__),
            report=VerificationReport(
                verdict=verdict,
                causes=causes,
                contract=padding_contract,
                total_steps_checked=6,
                total_layers_checked=inspected,
                findings=(
                    [
                        ShearFinding(
                            step_idx=0,
                            layer_idx=0,
                            beam_idx=0,
                            cause=ShearCause.PAD_UNMASKED_STATE_WRITE,
                            expected="left-padded decode matches unpadded decode under LEFT_PAD_ONLY",
                            observed=f"conv_diff={conv_diff:.3e}, ssm_diff={ssm_diff:.3e}, logit_err={err:.4f}",
                            detail="LIVE Mamba-1 left-padding polluted cache state before active tokens began.",
                        )
                    ]
                    if causes
                    else []
                ),
                summary=(
                    f"{verdict.value}: Mamba-1 left-padding clean control "
                    f"(conv_diff={conv_diff:.2e}, ssm_diff={ssm_diff:.2e}, logit_err={err:.2e})."
                ),
            ),
            max_logit_err=err,
            diagnostics={"conv_diff": conv_diff, "ssm_diff": ssm_diff, "max_logit_err": err},
        )

    raise ValueError(f"Unknown Mamba scenario: {scenario}")  # pragma: no cover
