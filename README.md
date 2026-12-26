# stateshear

**Catch hybrid LLM (SSM / Mamba-2 / Gated-DeltaNet / Qwen3-Next / Qwen3.5) recurrent-state time-shear, beam-history grafts, and padding decay before they silently corrupt outputs. Zero GPUs.**

[![CI](https://github.com/krishna-bairagi/stateshear/actions/workflows/ci.yml/badge.svg)](https://github.com/krishna-bairagi/stateshear/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

```text
$ stateshear replay qwen3-next
╭──────────────────────── stateshear replay qwen3-next ────────────────────────╮
│ Verdict: COUNTEREXAMPLE                                                      │
│ Schedule: prefill(3) -> chunk(3) -> crop(-1)  [expected horizon = 5]         │
│   KV cache (full_attention)       : horizon = 5  OK                          │
│   Linear cache get_seq_length()   : reports = 5  LIE                         │
│   Conv1d shift register (W=4)     : horizon = 5  OK                          │
│   Recurrent / SSM state           : horizon = 3  SHEARED (-2 tokens!)        │
│ Causes: CONV_RECURRENT_INTRA_SHEAR, HYBRID_HORIZON_SHEAR, REPORTED_LENGTH_LIE│
╰──────────────────────────────────────────────────────────────────────────────╯
```

---

## Why `stateshear` Exists

Modern frontier models (**Qwen3-Next**, **Qwen3.5**, **Bamba**, **Jamba**, **Granite-MoE-Hybrid**, **Falcon-H1**, **Nemotron-H**, **Mamba-2**) interleave **Softmax KV-Attention** layers with **Linear-Attention / Mamba SSM** layers that maintain two extra stateful buffers per layer: a causal `Conv1d(W)` shift register and a compressed recurrent state matrix $S_t$.

Unlike KV caches — which roll back cleanly via tensor slicing (`k[:, :, :t]`) — recurrent states cannot be sliced backward. Under speculative decoding rollbacks (`DynamicCache.crop(-k)`), beam search (`reorder_cache`), or masked padding, four silent failure modes break hybrid caches **without raising a single exception**:

1. **Hybrid Horizon Time-Shear (`HYBRID_HORIZON_SHEAR` + `CONV_RECURRENT_INTRA_SHEAR` + `REPORTED_LENGTH_LIE`)**: `prefill(3) -> chunk(3) -> crop(-1)` leaves KV at `t=5`, `Conv1d` at `t=5`, and `get_seq_length()` claiming `5`, while `recurrent_states` rewinds to the stale `t=3` chunk-entry snapshot.
2. **Beam-Reorder History Graft (`BEAM_HISTORY_UNREORDERED`)**: `LinearAttentionCacheLayerMixin.reorder_cache(beam_idx)` reorders live `conv_states` and `recurrent_states`, but leaves `recurrent_states_history` in the old beam order — the next `crop(-1)` silently grafts Beam 0's historical recurrent matrix onto Beam 1's KV and Conv1d.
3. **3-Way Padding Stutter Violation (`PAD_CONV_SHIFT_EVICTION`, `PAD_NONZERO_DT_DECAY`, `PAD_UNMASKED_STATE_WRITE`)**: Zeroing hidden states on padded tokens (`m_t = 0`) still shifts zeros into `Conv1d` and decays $S_t$ via nonzero `dt_bias`.
4. **Chunk-vs-Step Semigroup Drift (`SEMIGROUP_ASSOCIATIVITY_DRIFT`)**: Chunked parallel scans diverge from sequential recurrence beyond componentwise floating-point rounding bounds.

---

## Live Empirical Matrix (10 Real `transformers==5.27.1` Architectures, Offline CPU, Zero Weight Downloads)

Every row below is reproduced live on CPU with `HF_HUB_OFFLINE=1 stateshear matrix` (random-init tiny configs, zero hub downloads):

| Model Family | Scenario | Verdict | Max Logit Err | Root Causes Caught |
|---|---|---|---:|---|
| `Qwen3NextForCausalLM` | `crop_default_shear` | **COUNTEREXAMPLE** | `0.003229` | `HYBRID_HORIZON_SHEAR`, `CONV_RECURRENT_INTRA_SHEAR`, `REPORTED_LENGTH_LIE` |
| `Qwen3NextForCausalLM` | `crop_sufficient_retention` (`k=1`) | **PROVEN** | `0.000000` | — *(clean control)* |
| `Qwen3NextForCausalLM` | `single_token_steps_crop` (`[1,1,1]`) | **PROVEN** | `0.000000` | — *(clean control)* |
| `Qwen3NextForCausalLM` | `beam_reorder_then_crop` | **COUNTEREXAMPLE** | `0.002362` | `BEAM_HISTORY_UNREORDERED` |
| `Qwen3NextForCausalLM` | `right_pad_decay` *(RoPE-matched)* | **COUNTEREXAMPLE** | `0.010811` | `PAD_CONV_SHIFT_EVICTION`, `PAD_NONZERO_DT_DECAY` |
| `Qwen3NextForCausalLM` | `right_pad_decay (left_pad_only)` | **CONTRACT_VIOLATION** | `0.000000` | `PADDING_CONTRACT_VIOLATION` |
| `Qwen3_5ForCausalLM` | `crop_default_shear` | **COUNTEREXAMPLE** | `0.000995` | `HYBRID_HORIZON_SHEAR`, `CONV_RECURRENT_INTRA_SHEAR`, `REPORTED_LENGTH_LIE` |
| `BambaForCausalLM` | `crop_default_shear` | **COUNTEREXAMPLE** | `0.000528` | `HYBRID_HORIZON_SHEAR`, `CONV_RECURRENT_INTRA_SHEAR`, `REPORTED_LENGTH_LIE` |
| `JambaForCausalLM` | `crop_default_shear` | **COUNTEREXAMPLE** | `0.000003` | `HYBRID_HORIZON_SHEAR`, `CONV_RECURRENT_INTRA_SHEAR`, `REPORTED_LENGTH_LIE` |
| `GraniteMoeHybridForCausalLM` | `crop_default_shear` | **COUNTEREXAMPLE** | `0.000001` | `HYBRID_HORIZON_SHEAR`, `CONV_RECURRENT_INTRA_SHEAR`, `REPORTED_LENGTH_LIE` |
| `FalconH1ForCausalLM` | `crop_default_shear` | **COUNTEREXAMPLE** | `0.000000` | **Caught via tensor-level substate horizon check (`dr3=0.0, dr5>0`) even when random-init logit diff ≈ 0!** |
| `NemotronHForCausalLM` | `crop_default_shear` | **COUNTEREXAMPLE** | `0.000000` | **Caught via tensor-level substate horizon check (`dr3=0.0, dr5>0`) even when random-init logit diff ≈ 0!** |
| `Lfm2ForCausalLM` | `crop_default_shear` *(Conv1d+KV, no SSM)* | **PROVEN** | `0.000000` | — *(clean conv-only hybrid control)* |
| `Mamba2ForCausalLM` | `mamba2_unpadded_clean` | **PROVEN** | `0.000001` | — *(clean control)* |
| `Mamba2ForCausalLM` | `mamba2_right_pad_decay` | **COUNTEREXAMPLE** | `2.954165` | `PAD_CONV_SHIFT_EVICTION`, `PAD_NONZERO_DT_DECAY` |
| `Mamba2ForCausalLM` | `mamba2_right_pad_decay (left_pad_only)` | **CONTRACT_VIOLATION** | `0.000000` | `PADDING_CONTRACT_VIOLATION` |
| `MambaForCausalLM` | `mamba1_left_pad_clean (left_pad_only)` | **PROVEN** | `0.000000` | — *(clean left-pad control)* |
| `MambaForCausalLM` | `mamba1_right_pad_decay` | **COUNTEREXAMPLE** | `1.499976` | `PAD_CONV_SHIFT_EVICTION`, `PAD_NONZERO_DT_DECAY` |

> **Why state-level verification beats naive logit diffing:** On `FalconH1ForCausalLM` and `NemotronHForCausalLM`, tiny random-init next-token logit error is `< 1e-6`, yet `recurrent_states` is bit-for-bit rewound to `t=3` while KV & Conv1d sit at `t=5`. `stateshear` catches the exact substate shear deterministically.

---

## Install & 60-Second Quickstart

```bash
# Base wheel: pure Python + NumPy (zero torch / transformers / GPU required)
pip install stateshear

# Optional: enable live offline Hugging Face hybrid/SSM model auditing
pip install "stateshear[transformers]"
```

Run the <100 ms zero-GPU demo, replay, bounded schedule sweep, static AST linter, and 26-case benchmark:

```bash
stateshear demo
stateshear replay qwen3-next --html-out report.html --sarif-out report.sarif
stateshear sweep --prefix-len 3 --max-added 5 --keep 0
stateshear verify captured_rollback.npz --json
stateshear lint path/to/hybrid_cache.py --fail-on warning --sarif-out lint.sarif
stateshear minimize failing_schedule.json --keep 0 --repro-out reproducer.py
stateshear bench
HF_HUB_OFFLINE=1 stateshear matrix
```

### Drop-in Pytest Plugin & Contract Assertions

Installing `stateshear` automatically registers a `pytest11` plugin providing zero-boilerplate contract fixtures:

```python
from stateshear import CacheOp, CacheOpKind, HybridCacheConfig

def test_my_hybrid_rollback_contract(stateshear_assert_clean):
    schedule = [
        CacheOp(kind=CacheOpKind.PREFILL, num_tokens=3),
        CacheOp(kind=CacheOpKind.CHUNK_STEP, num_tokens=3),
        CacheOp(kind=CacheOpKind.CROP, crop_delta=-1),
    ]
    stateshear_assert_clean(schedule, HybridCacheConfig(recurrent_states_to_keep=1))
```

### Audit Any Custom Hugging Face Hybrid Model on CPU

```python
from stateshear.adapters.hf_hybrid_probe import audit_hf_model_rollback

result = audit_hf_model_rollback(my_hybrid_model, model_family="MyCustomHybrid")
assert result.report.verdict == "PROVEN", result.report.summary
```

### Verify Captured `.npz` Snapshots from Any Runtime (vLLM, SGLang, TensorRT-LLM, llama.cpp)

```python
import numpy as np
from stateshear import verify_captured_rollback_npz

report = verify_captured_rollback_npz("captured_rollback.npz")
print(report.verdict, report.causes)
```

---

## Architecture & Five-Valued Epistemic Lattice

Every verifier in `stateshear` outputs one of five explicit verdicts — **never conflating abstention with proof**:

| Verdict | Exit Code | Meaning |
|---|---:|---|
| `PROVEN` | `0` | Exact invariant holds over the verified inputs (or componentwise Higham ULP bound satisfied). |
| `BOUNDED` | `0` | Exhaustively verified across every schedule in the finite bounded domain (e.g., all compositions up to `N` added tokens). |
| `COUNTEREXAMPLE` | `1` | Exact witness demonstrating horizon shear, beam-history graft, padding decay, Conv1d contamination, or semigroup drift. |
| `UNKNOWN` | `3` | Honest abstention: nonlinear recurrence, FP overflow/underflow/vacuous envelope, ULP grey zone, empty schedule, or non-discriminating oracle. |
| `CONTRACT_VIOLATION` | `4` | Caller broke the declared `PaddingContract` (`LEFT_PAD_ONLY` or `NO_PADDING`); never misattributed as a model bug. |
| *(CLI / parse error)* | `2` | Invalid arguments, malformed `.npz`/`.json`, or Python parse error (`SS000`). |

### Core Engines

1. **Engine 1 — Hybrid Horizon & Lineage Automaton (`stateshear.horizon`)**: Exact integer token horizons and globally unique per-beam lineages across `FULL_ATTENTION`, `SLIDING_ATTENTION`, `LINEAR_RECURRENT`, and `MAMBA_SSM` layers, plus framework-agnostic `.npz` captured-tensor verification (`verify_captured_rollback_npz`).
2. **Engine 2 — Affine Semigroup & Padding Stutter Prover (`stateshear.semigroup`)**:
   - Exact rational `fractions.Fraction` semigroup associativity prover (zero rounding noise).
   - Componentwise Higham forward-error ULP verifier for `float64`/`float32`/`float16`/`bfloat16` using true unit roundoff (`u = 2^-53, 2^-24, 2^-11, 2^-8`), per-row non-zero counts, and overflow/underflow/vacuity abstention.
   - Exact 0-ULP mask-zero stutter identity (`m_t = 0 => S_t == S_{t-1}, C_t == C_{t-1}, A_t == I, B_t == 0`).
3. **Engine 3 — Exact Conv1d(W) Provenance & BF16 CRC-16-CCITT Sentinel (`stateshear.conv`)**: Zero-collision verification over 1D active ordinals and 2D `(beam_id, active_pos)` provenance pairs, plus optional 48-bit tiled bipolar CRC-16-CCITT (`poly=0x1021`) diagnostic probes.
4. **Non-Executing AST Linter (`stateshear.lint`)**: Static rules `SS000`–`SS005` catching `transformers/cache_utils.py` `SS002` with **0 findings / 0 warnings** on `modeling_llama.py`.
5. **Fixpoint Zeller `ddmin` + Standalone Zero-Dependency Reproducer (`stateshear.minimizer`)**: Shrinks failing schedules to a 1-minimal fixpoint and emits a self-contained pure-Python script (`python3 -I -S -O reproducer.py`) that reproduces every target cause with zero `stateshear` imports.

---

## Benchmark Summary (`StateShearBench`)

`stateshear bench` executes 26 deterministic cases in ~3 ms (including under `python -O`):

- **26 / 26 PASSED** (exact verdict + exact cause-set equality)
- **TP = 14, FP = 0, TN = 6, FN = 0**
- **UNKNOWN = 4 / 4, CONTRACT_VIOLATION = 2 / 2**

See [docs/DESIGN.md](docs/DESIGN.md) for mathematical definitions and threat model.

## License

Apache-2.0 — see [LICENSE](LICENSE).
