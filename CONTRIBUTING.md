# Contributing to `stateshear`

Thank you for your interest in contributing to `stateshear`.

## Development Setup

```bash
uv sync --extra dev
HF_HUB_OFFLINE=1 uv run ruff check src tests examples
HF_HUB_OFFLINE=1 uv run mypy --strict src
HF_HUB_OFFLINE=1 uv run pytest -v
HF_HUB_OFFLINE=1 uv run stateshear bench
```

## Engineering Standards

1. **Zero fabricated numbers**: All benchmark and compatibility matrix claims must be reproducible offline on CPU (`HF_HUB_OFFLINE=1`).
2. **Epistemic honesty**: Never return vacuous `PROVEN`. Return `UNKNOWN` when assumptions fail or checks are non-discriminating, and `CONTRACT_VIOLATION` when a caller breaks a declared `PaddingContract`.
3. **Pure-Python + NumPy base wheel**: Core verification (`horizon`, `semigroup`, `conv`, `lint`, `minimizer`, `cli`) must never require `torch`, `transformers`, or `pytest` at import time.
4. **Regression tests**: Every bug fix must ship with a targeted regression test under `tests/regression/`.
