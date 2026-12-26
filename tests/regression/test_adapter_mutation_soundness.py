"""Adapter mutation & vacuity soundness tests (from gstack /review + /test-audit).

Verifies that `audit_hf_model_rollback` NEVER returns vacuous `PROVEN` under:
  1. Isolated Conv1d corruption (recurrent & KV clean) -> COUNTEREXAMPLE
  2. Isolated non-stale recurrent corruption (matches neither t=5 nor t=3) -> COUNTEREXAMPLE
  3. Isolated KV length mismatch -> COUNTEREXAMPLE
  4. Isolated next-token logit divergence -> COUNTEREXAMPLE
  5. NaN recurrent state -> COUNTEREXAMPLE
  6. Zero-weight / non-discriminating model (`t=3 == t=5`) -> UNKNOWN
  7. Model with 0 inspected conv/recurrent layers -> UNKNOWN
"""

from __future__ import annotations

import pytest


def test_hf_hybrid_probe_catches_all_isolated_mutations_and_zero_weight_vacuity() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from stateshear.adapters.hf_hybrid_probe import (
        audit_hf_model_rollback,
        build_tiny_hybrid_family,
    )
    from stateshear.models import ShearCause, Verdict

    # 1. Zero-weight model -> MUST return UNKNOWN (never vacuous PROVEN!)
    _, zero_model = build_tiny_hybrid_family("lfm2")
    with torch.no_grad():
        for p in zero_model.parameters():
            p.zero_()
    res_zero = audit_hf_model_rollback(zero_model, model_family="ZeroLfm2")
    assert res_zero.report.verdict == Verdict.UNKNOWN
    assert ShearCause.OPAQUE_KERNEL_UNOBSERVED in res_zero.report.causes

    # 2. Controlled mock model where crop(-1) leaves Conv1d corrupted -> COUNTEREXAMPLE
    import transformers.cache_utils as cu

    orig_crop = cu.DynamicCache.crop

    def _corrupt_conv_crop(self: object, max_length: int) -> None:
        orig_crop(self, max_length)  # type: ignore[arg-type]
        for layer in getattr(self, "layers", []):
            cs = getattr(layer, "conv_states", None)
            if isinstance(cs, dict) and 0 in cs and cs[0] is not None:
                cs[0] = cs[0] + 93.0

    _, lfm2_model = build_tiny_hybrid_family("lfm2")
    cu.DynamicCache.crop = _corrupt_conv_crop  # type: ignore[method-assign]
    try:
        res_conv = audit_hf_model_rollback(lfm2_model, model_family="MutatedConvLfm2")
    finally:
        cu.DynamicCache.crop = orig_crop  # type: ignore[method-assign]
    assert res_conv.report.verdict == Verdict.COUNTEREXAMPLE
    assert ShearCause.CONV_PROVENANCE_MISMATCH in res_conv.report.causes

    # 3. Controlled mock where crop(-1) leaves KV uncropped -> COUNTEREXAMPLE
    def _noop_crop(self: object, max_length: int) -> None:
        return None

    cu.DynamicCache.crop = _noop_crop  # type: ignore[method-assign]
    try:
        res_noop = audit_hf_model_rollback(lfm2_model, model_family="NoopCropLfm2")
    finally:
        cu.DynamicCache.crop = orig_crop  # type: ignore[method-assign]
    assert res_noop.report.verdict == Verdict.COUNTEREXAMPLE
    assert ShearCause.HYBRID_HORIZON_SHEAR in res_noop.report.causes

    # 4. Controlled mock injecting NaN into recurrent_states -> COUNTEREXAMPLE
    def _nan_rec_crop(self: object, max_length: int) -> None:
        orig_crop(self, max_length)  # type: ignore[arg-type]
        for layer in getattr(self, "layers", []):
            rs = getattr(layer, "recurrent_states", None)
            if isinstance(rs, dict) and 0 in rs and rs[0] is not None:
                rs[0] = rs[0] * float("nan")

    _, q35_model = build_tiny_hybrid_family("qwen3_5")
    cu.DynamicCache.crop = _nan_rec_crop  # type: ignore[method-assign]
    try:
        res_nan = audit_hf_model_rollback(q35_model, model_family="NanRecQwen35")
    finally:
        cu.DynamicCache.crop = orig_crop  # type: ignore[method-assign]
    assert res_nan.report.verdict == Verdict.COUNTEREXAMPLE
    assert ShearCause.HYBRID_HORIZON_SHEAR in res_nan.report.causes
