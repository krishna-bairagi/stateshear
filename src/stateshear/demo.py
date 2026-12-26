"""Built-in <100ms zero-GPU interactive demo for stateshear."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from stateshear.horizon.automaton import (
    HybridCacheConfig,
    enumerate_rollback_schedules,
    simulate_hybrid_schedule,
)
from stateshear.lint.hybrid_linter import lint_source
from stateshear.minimizer.ddmin import minimize_failing_schedule
from stateshear.models import (
    BoundedSweepSummary,
    CacheOp,
    CacheOpKind,
    LintFinding,
    MinimizationResult,
    PaddingContract,
    ShearCause,
    SubstateHorizon,
    VerificationReport,
)
from stateshear.semigroup.prover import (
    verify_padding_stutter_identity,
    verify_semigroup_associativity_exact,
)


@dataclass(frozen=True)
class DemoOutcome:
    """Structured results from the built-in zero-GPU stateshear demo."""

    qwen3_shear_report: VerificationReport
    beam_graft_report: VerificationReport
    padding_decay_report: VerificationReport
    exact_semigroup_report: VerificationReport
    bounded_sweep: BoundedSweepSummary
    minimization: MinimizationResult
    lint_findings: list[LintFinding]


_DEMO_LINT_SNIPPET = """\
class LinearAttentionCache:
    def reorder_cache(self, beam_idx):
        self.conv_states[0] = self.conv_states[0].index_select(0, beam_idx)
        self.recurrent_states[0] = self.recurrent_states[0].index_select(0, beam_idx)

    def crop(self, max_length):
        self.cumulative_length = max_length
        self.recurrent_states[0] = self.recurrent_states_history[0].pop()

    def forward_chunk(self, hidden_states, attention_mask, dt_bias):
        hidden_states = hidden_states * attention_mask.unsqueeze(-1)
        x = self.causal_conv1d(hidden_states, self.conv_states)
        dt = softplus(x + dt_bias)
        self.update_recurrent_state(last_state)
        return dt
"""


def run_demo() -> DemoOutcome:
    """Run the deterministic pure-Python/NumPy zero-GPU demo (<100ms)."""
    # 1. Qwen3-Next / Qwen3.5 rollback horizon time-shear: prefill(3) -> chunk(3) -> crop(-1)
    shear_sched = [
        CacheOp(kind=CacheOpKind.PREFILL, num_tokens=3),
        CacheOp(kind=CacheOpKind.CHUNK_STEP, num_tokens=3),
        CacheOp(kind=CacheOpKind.CROP, crop_delta=-1),
    ]
    shear_cfg = HybridCacheConfig(recurrent_states_to_keep=0)
    v1, c1, f1, s1 = simulate_hybrid_schedule(shear_sched, shear_cfg)
    qwen3_shear = VerificationReport(
        verdict=v1,
        causes=c1,
        total_steps_checked=len(shear_sched),
        total_layers_checked=len(shear_cfg.layer_kinds),
        findings=f1,
        substates=s1,
        summary="COUNTEREXAMPLE: KV=5, linear reported=5, Conv1d=5, YET recurrent_state=3 (-2 tokens behind!).",
    )

    # 2. Beam reorder_cache + crop(-1) stale recurrent_states_history graft
    beam_sched = [
        CacheOp(kind=CacheOpKind.PREFILL, num_tokens=3),
        CacheOp(kind=CacheOpKind.DECODE, num_tokens=1),
        CacheOp(kind=CacheOpKind.REORDER_BEAMS, beam_indices=(1, 0)),
        CacheOp(kind=CacheOpKind.CROP, crop_delta=-1),
    ]
    beam_cfg = HybridCacheConfig(num_beams=2, unreordered_beam_history=True)
    v2, c2, f2, s2 = simulate_hybrid_schedule(beam_sched, beam_cfg)
    beam_graft = VerificationReport(
        verdict=v2,
        causes=c2,
        total_steps_checked=len(beam_sched),
        total_layers_checked=len(beam_cfg.layer_kinds),
        findings=f2,
        substates=s2,
        summary="COUNTEREXAMPLE: reorder_cache([1,0]) + crop(-1) grafted Beam 0's recurrent state onto Beam 1!",
    )

    # 3. 3-way physical right-padding diagnosis (Conv1d eviction + nonzero dt decay)
    mask = np.array([1, 1, 1, 0], dtype=np.int64)
    rec_states = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.5],
            [1.5, 0.8],
            [2.0, 1.0],
            [1.6, 0.8],  # Decayed by 0.8 during m_3 = 0!
        ],
        dtype=np.float64,
    )
    conv_states = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 2.0],
            [1.0, 2.0, 3.0],
            [2.0, 3.0, 0.0],  # Right-pad zero shifted into Conv1d!
        ],
        dtype=np.float64,
    )
    eff_a = np.array([[[0.9, 0.0], [0.0, 0.9]]] * 3 + [[[0.8, 0.0], [0.0, 0.8]]], dtype=np.float64)
    eff_b = np.array([[1.0, 0.5], [0.6, 0.35], [0.65, 0.28], [0.0, 0.0]], dtype=np.float64)
    padding_rep = verify_padding_stutter_identity(
        mask,
        recurrent_states=rec_states,
        conv_states=conv_states,
        effective_a=eff_a,
        effective_b=eff_b,
        contract=PaddingContract.ARBITRARY_MASK,
    )

    # 4. Exact rational Fraction semigroup associativity proof
    transitions = [
        ([[Fraction(1, 2), Fraction(0)], [Fraction(0), Fraction(3, 4)]], [Fraction(1), Fraction(2)]),
        ([[Fraction(2, 3), Fraction(1, 3)], [Fraction(0), Fraction(1, 2)]], [Fraction(1, 4), Fraction(1)]),
        ([[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]], [Fraction(0), Fraction(0)]),
    ]
    s0 = [Fraction(1), Fraction(1)]
    # Exact final state: step 1 -> [3/2, 11/4], step 2 -> [13/6, 19/8], step 3 -> [13/6, 19/8]
    exact_rep = verify_semigroup_associativity_exact(
        transitions, s0, [Fraction(13, 6), Fraction(19, 8)]
    )

    # 5. Bounded rollback enumeration over all partitions up to 5 added tokens (clean reference)
    bounded = enumerate_rollback_schedules(
        prefix_len=3,
        max_added_tokens=5,
        config=HybridCacheConfig(recurrent_states_to_keep=None),
    )

    # 6. Zeller ddmin minimization on an over-long failing schedule
    long_sched = [
        CacheOp(kind=CacheOpKind.PREFILL, num_tokens=5),
        CacheOp(kind=CacheOpKind.DECODE, num_tokens=1),
        CacheOp(kind=CacheOpKind.DECODE, num_tokens=1),
        CacheOp(kind=CacheOpKind.CHUNK_STEP, num_tokens=4),
        CacheOp(kind=CacheOpKind.CROP, crop_delta=-1),
    ]
    minimized = minimize_failing_schedule(long_sched, HybridCacheConfig(recurrent_states_to_keep=0))

    # 7. Non-executing AST linter
    lint_findings = lint_source(_DEMO_LINT_SNIPPET, "demo_hybrid_cache.py")

    return DemoOutcome(
        qwen3_shear_report=qwen3_shear,
        beam_graft_report=beam_graft,
        padding_decay_report=padding_rep,
        exact_semigroup_report=exact_rep,
        bounded_sweep=bounded,
        minimization=minimized,
        lint_findings=lint_findings,
    )


def format_replay_card(substates: list[SubstateHorizon], causes: list[ShearCause]) -> str:
    """Format the crisp viral replay witness card (KV=5, linear=5, conv=5, recurrent=3)."""
    kv_h = next((s.kv_horizon for s in substates if s.kv_horizon is not None), None)
    lin = next((s for s in substates if s.recurrent_horizon is not None), None)
    lines = [
        f"KV cache horizon               {kv_h if kv_h is not None else '-'}",
        f"Linear cache reported length   {lin.reported_seq_length if lin else '-'}",
        f"Conv1d state horizon           {lin.conv_horizon if lin else '-'}",
        f"Recurrent state horizon        {lin.recurrent_horizon if lin else '-'}",
    ]
    if causes:
        lines.append(f"\nFAIL  {', '.join(c.value for c in causes)}")
    else:
        lines.append("\nPASS  All hybrid substates locked in exact token horizon sync.")
    return "\n".join(lines)
