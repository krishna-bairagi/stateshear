"""Live offline CPU `transformers` integration tests (zero weight downloads).

Tests REAL installed Hugging Face models across 10 hybrid/SSM architectures:
  - Qwen3NextForCausalLM: crop shear + 2 passing controls + beam-reorder history graft + right-pad
  - Qwen3_5ForCausalLM, BambaForCausalLM, JambaForCausalLM, GraniteMoeHybridForCausalLM,
    FalconH1ForCausalLM, NemotronHForCausalLM: live silent crop(-1) recurrent rewind (KV=5/Conv=5/Rec=3)
  - Lfm2ForCausalLM: live Conv1d+KV clean control (PROVEN, 0.0 error)
  - Mamba2ForCausalLM: unpadded clean + right-pad decay + LEFT_PAD_ONLY contract violation
  - MambaForCausalLM: left-pad clean control + right-pad decay (~1.50 logit error)
  - Live AST lint against installed `transformers/cache_utils.py` + 0% FPR on `modeling_llama.py`
"""

from __future__ import annotations

from pathlib import Path

import pytest

from stateshear.lint.hybrid_linter import lint_path
from stateshear.models import PaddingContract, ShearCause, Verdict


def test_live_qwen3_next_crop_shear_and_controls() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from stateshear.adapters.qwen3_next_adapter import run_qwen3_next_scenario

    # 1. Default crop(-1) -> LIVE COUNTEREXAMPLE (KV=5, linear=5, conv=5, rec=3!)
    shear = run_qwen3_next_scenario("crop_default_shear")
    assert shear.report.verdict == Verdict.COUNTEREXAMPLE
    assert ShearCause.HYBRID_HORIZON_SHEAR in shear.report.causes
    assert ShearCause.CONV_RECURRENT_INTRA_SHEAR in shear.report.causes
    assert ShearCause.REPORTED_LENGTH_LIE in shear.report.causes
    assert shear.diagnostics["diff_rec_vs_t3"] < 1e-6
    assert shear.diagnostics["diff_rec_vs_t5"] > 1e-4
    assert shear.diagnostics["diff_conv_vs_t5"] < 1e-6
    assert shear.max_logit_err > 1e-4

    # 2. Passing control A: recurrent_states_to_keep=1 -> PROVEN
    fixed = run_qwen3_next_scenario("crop_sufficient_retention")
    assert fixed.report.verdict == Verdict.PROVEN
    assert fixed.report.causes == []
    assert fixed.max_logit_err < 1e-4

    # 3. Passing control B: single-token steps [1, 1, 1] -> PROVEN
    single = run_qwen3_next_scenario("single_token_steps_crop")
    assert single.report.verdict == Verdict.PROVEN
    assert single.report.causes == []
    assert single.max_logit_err < 1e-4


def test_live_qwen3_next_beam_reorder_history_graft_and_padding() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from stateshear.adapters.qwen3_next_adapter import run_qwen3_next_scenario

    # LIVE beam-reorder history graft in transformers LinearAttentionCacheLayerMixin.reorder_cache
    beam = run_qwen3_next_scenario("beam_reorder_then_crop")
    assert beam.report.verdict == Verdict.COUNTEREXAMPLE
    assert ShearCause.BEAM_HISTORY_UNREORDERED in beam.report.causes
    assert beam.max_logit_err > 1e-4

    # Right-padding under ARBITRARY_MASK -> COUNTEREXAMPLE
    rpad = run_qwen3_next_scenario("right_pad_decay", padding_contract=PaddingContract.ARBITRARY_MASK)
    assert rpad.report.verdict == Verdict.COUNTEREXAMPLE
    assert rpad.max_logit_err > 1e-3

    # Right-padding under LEFT_PAD_ONLY -> CONTRACT_VIOLATION
    rpad_left = run_qwen3_next_scenario("right_pad_decay", padding_contract=PaddingContract.LEFT_PAD_ONLY)
    assert rpad_left.report.verdict == Verdict.CONTRACT_VIOLATION
    assert rpad_left.report.causes == [ShearCause.PADDING_CONTRACT_VIOLATION]


def test_live_7_additional_hf_hybrid_families_and_lfm2_clean_control() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from stateshear.adapters.hf_hybrid_probe import HybridFamily, run_hybrid_family_crop

    sheared_families: list[HybridFamily] = [
        "qwen3_5",
        "bamba",
        "jamba",
        "granite_moe_hybrid",
        "falcon_h1",
        "nemotron_h",
    ]
    for fam in sheared_families:
        res = run_hybrid_family_crop(fam)
        assert res.report.verdict == Verdict.COUNTEREXAMPLE, f"{fam} expected COUNTEREXAMPLE: {res.report.summary}"
        assert ShearCause.HYBRID_HORIZON_SHEAR in res.report.causes
        assert ShearCause.INSUFFICIENT_ROLLBACK_HISTORY in res.report.causes
        assert res.diagnostics["min_rec_diff_stale"] < 1e-6
        assert res.diagnostics["max_rec_diff_target"] > 1e-7
        assert res.diagnostics["max_conv_diff_target"] < 1e-5

    # Lfm2 has Conv1d + KV (NO recurrent state) -> genuine PROVEN clean control!
    lfm2 = run_hybrid_family_crop("lfm2")
    assert lfm2.report.verdict == Verdict.PROVEN
    assert lfm2.report.causes == []
    assert lfm2.max_logit_err < 1e-6


def test_live_mamba2_and_mamba1_padding_and_18_row_compatibility_matrix() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from stateshear.adapters.mamba_adapter import run_mamba_scenario
    from stateshear.adapters.matrix import run_compatibility_matrix

    m2_clean = run_mamba_scenario("mamba2_unpadded_clean")
    assert m2_clean.report.verdict == Verdict.PROVEN
    assert m2_clean.max_logit_err < 1e-4

    m2_rpad = run_mamba_scenario("mamba2_right_pad_decay", padding_contract=PaddingContract.ARBITRARY_MASK)
    assert m2_rpad.report.verdict == Verdict.COUNTEREXAMPLE
    assert m2_rpad.max_logit_err > 0.1

    m1_lpad = run_mamba_scenario("mamba1_left_pad_clean", padding_contract=PaddingContract.LEFT_PAD_ONLY)
    assert m1_lpad.report.verdict == Verdict.PROVEN
    assert m1_lpad.max_logit_err < 1e-5

    m1_rpad = run_mamba_scenario("mamba1_right_pad_decay", padding_contract=PaddingContract.ARBITRARY_MASK)
    assert m1_rpad.report.verdict == Verdict.COUNTEREXAMPLE
    assert m1_rpad.max_logit_err > 0.5

    rows = run_compatibility_matrix()
    assert len(rows) == 18
    by_key = {(r.model_family, r.scenario): r for r in rows}
    assert by_key[("Qwen3NextForCausalLM", "crop_default_shear")].verdict == Verdict.COUNTEREXAMPLE
    assert by_key[("Qwen3NextForCausalLM", "crop_sufficient_retention")].verdict == Verdict.PROVEN
    assert by_key[("Qwen3NextForCausalLM", "single_token_steps_crop")].verdict == Verdict.PROVEN
    assert by_key[("Qwen3NextForCausalLM", "beam_reorder_then_crop")].verdict == Verdict.COUNTEREXAMPLE
    assert by_key[("Qwen3NextForCausalLM", "right_pad_decay")].verdict == Verdict.COUNTEREXAMPLE
    assert by_key[("Qwen3NextForCausalLM", "right_pad_decay (left_pad_only)")].verdict == Verdict.CONTRACT_VIOLATION
    for fam in (
        "Qwen3_5ForCausalLM",
        "BambaForCausalLM",
        "JambaForCausalLM",
        "GraniteMoeHybridForCausalLM",
        "FalconH1ForCausalLM",
        "NemotronHForCausalLM",
    ):
        assert by_key[(fam, "crop_default_shear")].verdict == Verdict.COUNTEREXAMPLE
    assert by_key[("Lfm2ForCausalLM", "crop_default_shear")].verdict == Verdict.PROVEN
    assert by_key[("Mamba2ForCausalLM", "mamba2_unpadded_clean")].verdict == Verdict.PROVEN
    assert by_key[("Mamba2ForCausalLM", "mamba2_right_pad_decay")].verdict == Verdict.COUNTEREXAMPLE
    assert by_key[("Mamba2ForCausalLM", "mamba2_right_pad_decay (left_pad_only)")].verdict == Verdict.CONTRACT_VIOLATION
    assert by_key[("MambaForCausalLM", "mamba1_left_pad_clean (left_pad_only)")].verdict == Verdict.PROVEN
    assert by_key[("MambaForCausalLM", "mamba1_right_pad_decay")].verdict == Verdict.COUNTEREXAMPLE


def test_live_ast_linter_catches_transformers_cache_utils_zero_fpr_on_llama() -> None:
    transformers = pytest.importorskip("transformers")
    tf_root = Path(transformers.__file__).resolve().parent
    cache_utils = tf_root / "cache_utils.py"
    assert cache_utils.exists()

    report = lint_path(cache_utils)
    assert report.files_scanned == 1
    assert report.parse_errors == 0
    rule_ids = {f.rule_id for f in report.findings}
    assert "SS002" in rule_ids

    llama_file = tf_root / "models" / "llama" / "modeling_llama.py"
    if llama_file.exists():
        llama_report = lint_path(llama_file)
        assert llama_report.parse_errors == 0
        assert llama_report.error_count == 0
        assert llama_report.warning_count == 0
        assert llama_report.findings == []
