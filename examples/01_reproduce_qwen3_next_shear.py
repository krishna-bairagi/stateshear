"""Example 1: Reproduce the live Qwen3-Next rollback time-shear & beam-history graft on CPU.

Run offline on CPU (zero downloaded weights):
    HF_HUB_OFFLINE=1 uv run python examples/01_reproduce_qwen3_next_shear.py
"""

from __future__ import annotations

import os

from stateshear.adapters.qwen3_next_adapter import run_qwen3_next_scenario

os.environ.setdefault("HF_HUB_OFFLINE", "1")


def main() -> None:
    for scenario in ("crop_default_shear", "crop_sufficient_retention", "beam_reorder_then_crop"):
        res = run_qwen3_next_scenario(scenario)  # type: ignore[arg-type]
        print(
            f"[{scenario}] verdict={res.report.verdict.value} "
            f"causes={[c.value for c in res.report.causes]} "
            f"max_logit_err={res.max_logit_err:.3e}"
        )


if __name__ == "__main__":
    main()
