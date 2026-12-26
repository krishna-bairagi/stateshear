# `stateshear` Design & Formal Semantics

## 1. Epistemic Verdict Lattice

`stateshear` strictly separates five epistemic states (`Verdict` enum in `src/stateshear/models.py`):

1. **`PROVEN`**: The mathematical property holds with exact equality (integer horizon/lineage, rational `Fraction` semigroup, 0-ULP mask-zero stutter, Conv1d provenance) or within a non-vacuous componentwise Higham forward-error envelope.
2. **`BOUNDED`**: Exhaustively verified over all schedules in a finite domain (e.g., all integer compositions of added tokens up to `max_added_tokens` and all valid crop depths).
3. **`COUNTEREXAMPLE`**: A concrete witness (`ShearFinding`) proves violation of one or more invariants in `ShearCause`.
4. **`UNKNOWN`**: Honest abstention whenever assumptions are violated or the check is non-discriminating (nonlinear RNNs, overflow/underflow, vacuous error envelopes, ULP grey zone, empty schedules, zero inspected cache layers, or indistinguishable reference states).
5. **`CONTRACT_VIOLATION`**: The caller violated an explicit `PaddingContract` (`LEFT_PAD_ONLY` or `NO_PADDING`). Contract violations take precedence so caller errors are never blamed on the model.

CLI exit precedence: `ERROR (2) > COUNTEREXAMPLE (1) > CONTRACT_VIOLATION (4) > UNKNOWN (3) > PROVEN/BOUNDED (0)`.

## 2. Engine 1: Per-Beam, Per-Layer Horizon & Lineage Automaton

Each active token emitted on beam $b$ receives a globally unique integer ID $(b+1)\cdot 10^6 + c_b$. For every step and every layer:
- **Full Attention**: KV lineage must exactly equal the beam's accepted logical prefix.
- **Sliding Attention ($W$)**: KV lineage must be a valid suffix of the accepted prefix with length $\le W$; cropping beyond retained window depth emits `INSUFFICIENT_ROLLBACK_HISTORY`.
- **Linear Recurrent / Mamba SSM**:
  - `conv_window` must equal the last $W - 1$ active tokens.
  - Every retained snapshot in `rec_history` must be a prefix of the beam's accepted prefix (catching latent `BEAM_HISTORY_UNREORDERED` immediately upon `REORDER_BEAMS`, even before a `CROP`).
  - Live `rec_lineage` must equal the beam's accepted prefix; mismatch with matching `conv_window` emits `CONV_RECURRENT_INTRA_SHEAR`, and stale `reported_seq_length == expected_horizon` emits `REPORTED_LENGTH_LIE`.

## 3. Engine 2: Affine Semigroup & Mask-Zero Stutter

### Exact Rational Semigroup
For linear-affine recurrences $S_t = A_t S_{t-1} + b_t$ over $\mathbb{Q}^D$ (`fractions.Fraction`), composition $(A_2, b_2) \circ (A_1, b_1) = (A_2 A_1, A_2 b_1 + b_2)$ is verified with zero rounding noise. Floating-point values are explicitly rejected from the exact API to avoid silent binary-rounding conversion drift.

### Componentwise Higham Forward-Error Envelope
For `float64` ($u=2^{-53}$), `float32` ($u=2^{-24}$), `float16` ($u=2^{-11}$), and `bfloat16` ($u=2^{-8}$), `verify_chunk_vs_step_fp` propagates per-coordinate error bounds:
$$e_t = |A_t| e_{t-1} + \gamma_{\text{nnz}(A_t, b_t)} \odot (|A_t| |s_{t-1}| + |b_t|)$$
where $\gamma_n = \frac{n u}{1 - n u}$ uses each row's actual non-zero operation count `nnz`. This prevents dense-dimension over-inflation (e.g., 64D identity matrices have `nnz=1`, never `nnz=64`) and prevents large coordinates from masking catastrophic errors in small coordinates. Overflow, working-precision subnormal/underflow regimes, and vacuous envelopes ($\ge 50\%$ of coordinate scale) abstain with `UNKNOWN`.

### Exact 0-ULP Mask-Zero Stutter Identity
On every padding step $m_t = 0$:
$$S_t = S_{t-1}, \quad C_t = C_{t-1}, \quad A_t = I, \quad B_t = 0$$
Non-finite states (`NaN`/`Inf`) never pass as equal. Explicit $(A_t, B_t)$ checks catch fixed-point coincidences ($S = 2, A = 0.5, B = 1$) that leave one trajectory unchanged while violating the operator identity.

## 4. Engine 3: Conv1d Provenance & BF16 CRC-16-CCITT Sentinel

- **Exact Provenance**: Verifies either 1D active-ordinal windows `(W-1,)` or 2D `(W-1, 2)` `(beam_id, active_pos)` pairs (catching cross-beam contamination even at identical active ordinals).
- **BF16 Sentinel**: Packs `(beam_id: 16b, active_pos: 16b, crc16_ccitt: 16b)` into 48 bipolar values tiled across `dim >= 48` channels. Any single-bit flip across any channel fails either tiled-parity or CRC-16-CCITT (`poly=0x1021, init=0xFFFF`).

## 5. Non-Executing AST Linter & Fixpoint `ddmin`

- `stateshear.lint` parses Python ASTs strictly without executing code, inspects real AST identifier/assignment/call nodes (immune to docstring bypass and read-only false positives), and catches deep-AST `RecursionError` as `SS000`.
- `stateshear.minimizer` alternates Zeller `ddmin` op deletion with binary-search token/crop shrinking until fixpoint, emitting a self-contained pure-Python reproducer (`python3 -I -S -O`) that enforces exact cause-set preservation.
