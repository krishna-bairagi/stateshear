"""Pytest plugin (`pytest11` entry point) exposing drop-in `stateshear` contract fixtures.

All `stateshear` imports are lazy inside fixtures so pytest discovery never eagerly loads
heavy modules or breaks unrelated test sessions.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest


@pytest.fixture
def stateshear_assert_clean() -> Callable[..., Any]:
    """Fixture returning `assert_hybrid_schedule_clean` for hybrid cache contract tests."""
    from stateshear.testing import assert_hybrid_schedule_clean

    return assert_hybrid_schedule_clean


@pytest.fixture
def stateshear_assert_padding_frozen() -> Callable[..., Any]:
    """Fixture returning `assert_padding_stutter_frozen` for SSM padding contract tests."""
    from stateshear.testing import assert_padding_stutter_frozen

    return assert_padding_stutter_frozen


@pytest.fixture
def stateshear_assert_conv_provenance() -> Callable[..., Any]:
    """Fixture returning `assert_conv_window_provenance` for Conv1d rollback tests."""
    from stateshear.testing import assert_conv_window_provenance

    return assert_conv_window_provenance


@pytest.fixture
def stateshear_config_factory() -> Callable[..., Any]:
    """Fixture returning a factory for `HybridCacheConfig` instances."""
    from stateshear.horizon.automaton import HybridCacheConfig

    def _make(**kwargs: Any) -> Any:
        return HybridCacheConfig(**kwargs)

    return _make


@pytest.fixture
def stateshear_qwen3_shear_schedule() -> list[Any]:
    """Canonical 3-op rollback schedule (`prefill(3) -> chunk(3) -> crop(-1)`)."""
    from stateshear.models import CacheOp, CacheOpKind

    return [
        CacheOp(kind=CacheOpKind.PREFILL, num_tokens=3),
        CacheOp(kind=CacheOpKind.CHUNK_STEP, num_tokens=3),
        CacheOp(kind=CacheOpKind.CROP, crop_delta=-1),
    ]
