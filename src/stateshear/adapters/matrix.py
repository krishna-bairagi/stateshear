"""Live Model x Cache-Behavior Compatibility Matrix runner (offline CPU).

Audits 10 real Hugging Face `transformers` hybrid & SSM architectures offline on CPU
with zero weight downloads (`HF_HUB_OFFLINE=1`), producing an 18-row empirical table
spanning rollback state shear, passing controls, beam-reorder history grafts,
conv-only hybrids, and padding contracts. Each row is isolated in try/except so a
single unsupported model class emits an honest `UNKNOWN` row instead of aborting.
"""

from __future__ import annotations

from collections.abc import Callable

from stateshear.adapters._common import LiveAdapterResult
from stateshear.adapters.hf_hybrid_probe import HybridFamily, run_hybrid_family_crop
from stateshear.adapters.mamba_adapter import run_mamba_scenario
from stateshear.adapters.qwen3_next_adapter import run_qwen3_next_scenario
from stateshear.models import CompatibilityRow, PaddingContract, ShearCause, Verdict


def _safe_row(
    fallback_family: str,
    label: str,
    fn: Callable[[], LiveAdapterResult],
) -> CompatibilityRow:
    try:
        res = fn()
        return CompatibilityRow(
            model_family=res.model_family,
            scenario=label,
            verdict=res.report.verdict,
            causes=list(res.report.causes),
            max_logit_err=round(res.max_logit_err, 6),
            detail=res.report.summary,
        )
    except Exception as exc:
        return CompatibilityRow(
            model_family=fallback_family,
            scenario=label,
            verdict=Verdict.UNKNOWN,
            causes=[ShearCause.OPAQUE_KERNEL_UNOBSERVED],
            max_logit_err=None,
            detail=f"UNKNOWN: adapter unavailable ({type(exc).__name__}: {exc})",
        )


def run_compatibility_matrix() -> list[CompatibilityRow]:
    """Run the full 18-row offline CPU Model x Cache-Behavior Compatibility Matrix."""
    rows: list[CompatibilityRow] = []

    qwen_scenarios = [
        ("crop_default_shear", PaddingContract.ARBITRARY_MASK),
        ("crop_sufficient_retention", PaddingContract.ARBITRARY_MASK),
        ("single_token_steps_crop", PaddingContract.ARBITRARY_MASK),
        ("beam_reorder_then_crop", PaddingContract.ARBITRARY_MASK),
        ("right_pad_decay", PaddingContract.ARBITRARY_MASK),
        ("right_pad_decay", PaddingContract.LEFT_PAD_ONLY),
    ]
    for sc, contract in qwen_scenarios:
        label = sc if contract == PaddingContract.ARBITRARY_MASK else f"{sc} ({contract.value})"
        rows.append(
            _safe_row(
                "Qwen3NextForCausalLM",
                label,
                lambda sc=sc, c=contract: run_qwen3_next_scenario(sc, padding_contract=c),  # type: ignore[misc]
            )
        )

    hybrid_families: list[HybridFamily] = [
        "qwen3_5",
        "bamba",
        "jamba",
        "granite_moe_hybrid",
        "falcon_h1",
        "nemotron_h",
        "lfm2",
    ]
    for family in hybrid_families:
        rows.append(
            _safe_row(
                family,
                "crop_default_shear",
                lambda fam=family: run_hybrid_family_crop(fam),  # type: ignore[misc]
            )
        )

    mamba_scenarios = [
        ("mamba2_unpadded_clean", PaddingContract.ARBITRARY_MASK),
        ("mamba2_right_pad_decay", PaddingContract.ARBITRARY_MASK),
        ("mamba2_right_pad_decay", PaddingContract.LEFT_PAD_ONLY),
        ("mamba1_left_pad_clean", PaddingContract.LEFT_PAD_ONLY),
        ("mamba1_right_pad_decay", PaddingContract.ARBITRARY_MASK),
    ]
    for sc, contract in mamba_scenarios:
        label = sc if contract == PaddingContract.ARBITRARY_MASK else f"{sc} ({contract.value})"
        fallback = "Mamba2ForCausalLM" if sc.startswith("mamba2") else "MambaForCausalLM"
        rows.append(
            _safe_row(
                fallback,
                label,
                lambda sc=sc, c=contract: run_mamba_scenario(sc, padding_contract=c),  # type: ignore[misc]
            )
        )

    return rows
