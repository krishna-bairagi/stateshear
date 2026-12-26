"""Drop-in pytest / CI assertion helpers for hybrid SSM / linear-attention cache contracts."""

from __future__ import annotations

from typing import Any

from numpy.typing import NDArray

from stateshear.conv.provenance import verify_conv_window_exact
from stateshear.horizon.automaton import HybridCacheConfig, simulate_hybrid_schedule
from stateshear.models import CacheOp, PaddingContract, Verdict, VerificationReport
from stateshear.semigroup.prover import verify_padding_stutter_identity


def assert_hybrid_schedule_clean(
    schedule: list[CacheOp],
    config: HybridCacheConfig | None = None,
) -> VerificationReport:
    """Assert that a hybrid cache operation schedule has zero time-shear or beam-graft bugs."""
    cfg = config or HybridCacheConfig()
    verdict, causes, findings, substates = simulate_hybrid_schedule(schedule, cfg)
    rep = VerificationReport(
        verdict=verdict,
        causes=causes,
        contract=cfg.padding_contract,
        total_steps_checked=len(schedule),
        total_layers_checked=len(cfg.layer_kinds),
        findings=findings,
        substates=substates,
    )
    if verdict in (Verdict.PROVEN, Verdict.BOUNDED):
        return rep
    lines = [
        f"stateshear rollback/schedule contract failed: verdict={verdict.value}",
        f"causes={[c.value for c in causes]}",
    ]
    for f in findings[:5]:
        lines.append(f"  - step={f.step_idx} layer={f.layer_idx} beam={f.beam_idx} {f.cause.value}: {f.detail}")
    raise AssertionError("\n".join(lines))


def assert_padding_stutter_frozen(
    attention_mask: NDArray[Any],
    *,
    recurrent_states: NDArray[Any],
    conv_states: NDArray[Any] | None = None,
    effective_a: NDArray[Any] | None = None,
    effective_b: NDArray[Any] | None = None,
    contract: PaddingContract = PaddingContract.ARBITRARY_MASK,
) -> VerificationReport:
    """Assert exact 0-ULP mask-zero stutter identity (m_t=0 => S_t == S_{t-1} and C_t == C_{t-1})."""
    rep = verify_padding_stutter_identity(
        attention_mask,
        recurrent_states=recurrent_states,
        conv_states=conv_states,
        effective_a=effective_a,
        effective_b=effective_b,
        contract=contract,
    )
    if rep.verdict == Verdict.PROVEN:
        return rep
    raise AssertionError(
        f"stateshear padding stutter failed: verdict={rep.verdict.value}, "
        f"causes={[c.value for c in rep.causes]}, summary={rep.summary}"
    )


def assert_conv_window_provenance(
    attention_mask: NDArray[Any],
    observed_conv_tags: NDArray[Any],
    *,
    kernel_size: int = 4,
) -> VerificationReport:
    """Assert exact Conv1d(W) terminal shift-register provenance."""
    rep = verify_conv_window_exact(attention_mask, observed_conv_tags, kernel_size=kernel_size)
    if rep.verdict == Verdict.PROVEN:
        return rep
    raise AssertionError(
        f"stateshear Conv1d provenance failed: verdict={rep.verdict.value}, "
        f"causes={[c.value for c in rep.causes]}, summary={rep.summary}"
    )
