"""Strict Pydantic v2 models and 5-valued epistemic verdict lattice for stateshear."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Verdict(StrEnum):
    """Five-valued epistemic verification verdict (never conflate abstention with proof)."""

    PROVEN = "PROVEN"
    BOUNDED = "BOUNDED"
    COUNTEREXAMPLE = "COUNTEREXAMPLE"
    UNKNOWN = "UNKNOWN"
    CONTRACT_VIOLATION = "CONTRACT_VIOLATION"


class PaddingContract(StrEnum):
    """Explicit padding precondition declared for a model or serving kernel."""

    ARBITRARY_MASK = "arbitrary_mask"
    LEFT_PAD_ONLY = "left_pad_only"
    NO_PADDING = "no_padding"


class LayerKind(StrEnum):
    """Hybrid cache layer archetype."""

    FULL_ATTENTION = "full_attention"
    SLIDING_ATTENTION = "sliding_attention"
    LINEAR_RECURRENT = "linear_recurrent"
    MAMBA_SSM = "mamba_ssm"


class CacheOpKind(StrEnum):
    """Canonical hybrid KV + recurrent cache lifecycle operations."""

    PREFILL = "prefill"
    CHUNK_STEP = "chunk_step"
    DECODE = "decode"
    CROP = "crop"
    REORDER_BEAMS = "reorder_beams"
    RESET = "reset"


class ShearCause(StrEnum):
    """Canonical cause taxonomy for hybrid SSM / linear-attention cache verification."""

    # Engine 1: Horizon, lineage & beam-history counterexamples
    HYBRID_HORIZON_SHEAR = "HYBRID_HORIZON_SHEAR"
    CONV_RECURRENT_INTRA_SHEAR = "CONV_RECURRENT_INTRA_SHEAR"
    REPORTED_LENGTH_LIE = "REPORTED_LENGTH_LIE"
    BEAM_HISTORY_UNREORDERED = "BEAM_HISTORY_UNREORDERED"
    BEAM_STORAGE_ALIAS = "BEAM_STORAGE_ALIAS"
    INSUFFICIENT_ROLLBACK_HISTORY = "INSUFFICIENT_ROLLBACK_HISTORY"
    SLIDING_WINDOW_MISMATCH = "SLIDING_WINDOW_MISMATCH"

    # Engine 2: Affine semigroup & 3-way physical padding corruption
    PAD_CONV_SHIFT_EVICTION = "PAD_CONV_SHIFT_EVICTION"
    PAD_NONZERO_DT_DECAY = "PAD_NONZERO_DT_DECAY"
    PAD_UNMASKED_STATE_WRITE = "PAD_UNMASKED_STATE_WRITE"
    SEMIGROUP_ASSOCIATIVITY_DRIFT = "SEMIGROUP_ASSOCIATIVITY_DRIFT"

    # Engine 3: Conv1d shift-register provenance
    CONV_PROVENANCE_MISMATCH = "CONV_PROVENANCE_MISMATCH"

    # Precondition violation (caller violated declared contract)
    PADDING_CONTRACT_VIOLATION = "PADDING_CONTRACT_VIOLATION"

    # Honest epistemic unknowns (UNKNOWN)
    NONLINEAR_TRANSITION_UNMODELED = "NONLINEAR_TRANSITION_UNMODELED"
    OPAQUE_KERNEL_UNOBSERVED = "OPAQUE_KERNEL_UNOBSERVED"
    ULP_PRECISION_GREY_ZONE = "ULP_PRECISION_GREY_ZONE"
    EMPTY_SCHEDULE = "EMPTY_SCHEDULE"


class CacheOp(BaseModel):
    """Single operation in a hybrid cache execution schedule (immutable & hashable)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: CacheOpKind
    num_tokens: int = Field(default=0, ge=0)
    crop_delta: int = Field(default=0, le=0)
    beam_indices: tuple[int, ...] | None = None
    attention_mask: tuple[int, ...] | None = None


class SubstateHorizon(BaseModel):
    """Per-beam, per-layer substate horizon & lineage snapshot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    layer_idx: int = Field(ge=0)
    layer_kind: LayerKind
    beam_idx: int = Field(ge=0)
    expected_horizon: int = Field(ge=0)
    expected_lineage: tuple[int, ...] = ()
    kv_horizon: int | None = None
    kv_lineage: tuple[int, ...] | None = None
    conv_horizon: int | None = None
    conv_window: tuple[int, ...] | None = None
    recurrent_horizon: int | None = None
    recurrent_lineage: tuple[int, ...] | None = None
    reported_seq_length: int | None = None
    storage_id: int | None = None


class ShearFinding(BaseModel):
    """Exact witness for a horizon shear, lineage graft, padding decay, or semigroup violation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    step_idx: int = Field(ge=0)
    layer_idx: int = Field(ge=0)
    beam_idx: int = Field(ge=0)
    cause: ShearCause
    expected: str
    observed: str
    detail: str


class VerificationReport(BaseModel):
    """Unified structured verification report across all engines."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    verdict: Verdict
    causes: list[ShearCause] = Field(default_factory=list)
    contract: PaddingContract = PaddingContract.ARBITRARY_MASK
    total_steps_checked: int = 0
    total_layers_checked: int = 0
    findings: list[ShearFinding] = Field(default_factory=list)
    substates: list[SubstateHorizon] = Field(default_factory=list)
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)
    summary: str = ""


class BoundedSweepSummary(BaseModel):
    """Exhaustive bounded schedule enumeration report over finite rollback partitions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    verdict: Verdict
    total_schedules: int
    passing_schedules: int
    failing_schedules: int
    first_counterexample: list[CacheOp] = Field(default_factory=list)
    causes: list[ShearCause] = Field(default_factory=list)
    elapsed_ms: float = 0.0


class LintFinding(BaseModel):
    """Non-executing static AST finding for hybrid cache & SSM glue anti-patterns."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_id: str
    severity: Literal["error", "warning"]
    file_path: str
    line: int = Field(ge=1)
    col: int = Field(ge=0)
    message: str
    snippet: str = ""
    remediation: str = ""


class LintReport(BaseModel):
    """Aggregated static AST lint report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    files_scanned: int = 0
    parse_errors: int = 0
    findings: list[LintFinding] = Field(default_factory=list)

    @property
    def error_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "warning")


class MinimizationResult(BaseModel):
    """Fixpoint Zeller ddmin result for a failing cache schedule."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    original_ops: int
    minimized_ops: int
    target_causes: list[ShearCause]
    preserved_causes: list[ShearCause]
    probes_executed: int
    minimized_schedule: list[CacheOp]
    reproducer_code: str


class CompatibilityRow(BaseModel):
    """Single row of the live Model x Cache-Behavior Compatibility Matrix."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_family: str
    scenario: str
    verdict: Verdict
    causes: list[ShearCause] = Field(default_factory=list)
    max_logit_err: float | None = None
    detail: str = ""


class BenchCaseResult(BaseModel):
    """Single case outcome in StateShearBench."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str
    category: str
    expected_verdict: Verdict
    observed_verdict: Verdict
    expected_causes: list[ShearCause] = Field(default_factory=list)
    observed_causes: list[ShearCause] = Field(default_factory=list)
    passed: bool
    elapsed_ms: float
    description: str


class BenchSummary(BaseModel):
    """Aggregate summary of StateShearBench."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_cases: int
    passed_cases: int
    failed_cases: int
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int
    unknown_expected: int
    unknown_matched: int
    contract_expected: int
    contract_matched: int
    total_elapsed_ms: float
    results: list[BenchCaseResult]
