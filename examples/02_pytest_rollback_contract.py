"""Example 2: Drop-in pytest/CI rollback & padding stutter contract verification (zero PyTorch).

Run:
    uv run python examples/02_pytest_rollback_contract.py
"""

from __future__ import annotations

import numpy as np

from stateshear import (
    CacheOp,
    CacheOpKind,
    HybridCacheConfig,
    assert_conv_window_provenance,
    assert_hybrid_schedule_clean,
    assert_padding_stutter_frozen,
)


def main() -> None:
    assert_hybrid_schedule_clean(
        [
            CacheOp(kind=CacheOpKind.PREFILL, num_tokens=3),
            CacheOp(kind=CacheOpKind.CHUNK_STEP, num_tokens=3),
            CacheOp(kind=CacheOpKind.CROP, crop_delta=-1),
        ],
        HybridCacheConfig(recurrent_states_to_keep=1),
    )
    assert_padding_stutter_frozen(
        np.array([1, 1, 0], dtype=np.int64),
        recurrent_states=np.array([[0.0], [1.0], [2.0], [2.0]]),
    )
    assert_conv_window_provenance(
        np.array([1, 1, 1, 1], dtype=np.int64),
        np.array([2, 3, 4], dtype=np.int64),
    )
    print("All hybrid rollback, padding stutter, and Conv1d provenance contracts PROVEN!")


if __name__ == "__main__":
    main()
