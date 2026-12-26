# Changelog

## v0.1.0

### Added
- **Engine 1 (`stateshear.horizon`)**: Exact per-beam, per-layer horizon & lineage automaton across `FULL_ATTENTION`, `SLIDING_ATTENTION`, `LINEAR_RECURRENT`, and `MAMBA_SSM`, bounded rollback schedule sweep, and framework-agnostic captured-tensor `.npz` rollback verifier (`verify_captured_rollback_npz`).
- **Engine 2 (`stateshear.semigroup`)**: Exact rational `fractions.Fraction` affine semigroup associativity prover, componentwise Higham forward-error ULP verifier for `float64`/`float32`/`float16`/`bfloat16` with overflow/underflow/vacuity abstention, and exact 0-ULP mask-zero stutter identity verifier with 3-way physical diagnosis.
- **Engine 3 (`stateshear.conv`)**: Exact integer Conv1d(W) shift-register provenance verifier supporting both 1D active ordinals and 2D `(beam_id, active_pos)` pairs, plus BF16-safe tiled bipolar CRC-16-CCITT diagnostic sentinels.
- **Live Offline CPU Adapters (`stateshear.adapters`)**: Universal `audit_hf_model_rollback` plus 18-row Model x Cache-Behavior Compatibility Matrix across 10 real Hugging Face architectures (`Qwen3Next`, `Qwen3.5`, `Bamba`, `Jamba`, `GraniteMoeHybrid`, `FalconH1`, `NemotronH`, `Lfm2`, `Mamba2`, `Mamba1`).
- **Non-Executing AST Linter (`stateshear.lint`)**: Rules `SS000`–`SS005` with SARIF 2.1.0 output and `--fail-on` CI gating.
- **Fixpoint Zeller `ddmin` Minimizer (`stateshear.minimizer`)**: Emits self-contained zero-`stateshear` reproducer scripts verified under `python3 -I -S -O`.
- **Pytest11 Plugin & CLI (`stateshear.pytest_plugin`, `stateshear.cli`)**: Drop-in pytest fixtures and full CLI (`demo`, `replay`, `sweep`, `verify`, `lint`, `minimize`, `matrix`, `bench`).
- **Benchmark (`StateShearBench`)**: 26-case deterministic verification suite (`TP=14, FP=0, TN=6, FN=0, UNKNOWN=4/4, CONTRACT=2/2`).
