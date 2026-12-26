"""stateshear: Hybrid SSM / Linear-Attention / Mamba-2 / Qwen3-Next cache verifier."""

from stateshear.bench.suite import run_benchmark
from stateshear.conv.provenance import (
    ConvTag,
    crc16_ccitt,
    decode_conv_sentinel_bf16,
    encode_conv_sentinel_bf16,
    verify_conv_window_exact,
)
from stateshear.demo import format_replay_card, run_demo
from stateshear.horizon.automaton import (
    HybridCacheConfig,
    enumerate_rollback_schedules,
    simulate_hybrid_schedule,
)
from stateshear.horizon.trace_verify import (
    verify_captured_rollback_arrays,
    verify_captured_rollback_npz,
)
from stateshear.lint.hybrid_linter import lint_path, lint_source
from stateshear.minimizer.ddmin import (
    generate_standalone_schedule_reproducer,
    minimize_failing_schedule,
)
from stateshear.models import (
    BenchCaseResult,
    BenchSummary,
    BoundedSweepSummary,
    CacheOp,
    CacheOpKind,
    CompatibilityRow,
    LayerKind,
    LintFinding,
    LintReport,
    MinimizationResult,
    PaddingContract,
    ShearCause,
    ShearFinding,
    SubstateHorizon,
    Verdict,
    VerificationReport,
)
from stateshear.semigroup.prover import (
    compose_affine_exact,
    verify_chunk_vs_step_fp,
    verify_padding_stutter_identity,
    verify_semigroup_associativity_exact,
)
from stateshear.testing import (
    assert_conv_window_provenance,
    assert_hybrid_schedule_clean,
    assert_padding_stutter_frozen,
)

__version__ = "0.1.0"

__all__ = [
    "BenchCaseResult",
    "BenchSummary",
    "BoundedSweepSummary",
    "CacheOp",
    "CacheOpKind",
    "CompatibilityRow",
    "ConvTag",
    "HybridCacheConfig",
    "LayerKind",
    "LintFinding",
    "LintReport",
    "MinimizationResult",
    "PaddingContract",
    "ShearCause",
    "ShearFinding",
    "SubstateHorizon",
    "Verdict",
    "VerificationReport",
    "__version__",
    "assert_conv_window_provenance",
    "assert_hybrid_schedule_clean",
    "assert_padding_stutter_frozen",
    "compose_affine_exact",
    "crc16_ccitt",
    "decode_conv_sentinel_bf16",
    "encode_conv_sentinel_bf16",
    "enumerate_rollback_schedules",
    "format_replay_card",
    "generate_standalone_schedule_reproducer",
    "lint_path",
    "lint_source",
    "minimize_failing_schedule",
    "run_benchmark",
    "run_demo",
    "simulate_hybrid_schedule",
    "verify_captured_rollback_arrays",
    "verify_captured_rollback_npz",
    "verify_chunk_vs_step_fp",
    "verify_conv_window_exact",
    "verify_padding_stutter_identity",
    "verify_semigroup_associativity_exact",
]
