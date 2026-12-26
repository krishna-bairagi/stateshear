"""Shared helpers for offline CPU PyTorch / Hugging Face adapters."""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from stateshear.models import VerificationReport


@dataclass(frozen=True)
class LiveAdapterResult:
    """Result from executing a live offline CPU `transformers` hybrid/SSM test."""

    model_family: str
    scenario: str
    transformers_version: str
    torch_version: str
    report: VerificationReport
    max_logit_err: float
    diagnostics: dict[str, float | int | str] = field(default_factory=dict)


def require_transformers() -> tuple[Any, Any]:
    """Import `torch` and `transformers`, validating minimum supported API."""
    try:
        torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
    except ImportError as exc:
        raise ImportError(
            "Live model adapters require optional dependencies: "
            "install with `pip install 'stateshear[transformers]'`."
        ) from exc
    return torch, transformers


@contextmanager
def cpu_seed_guard(torch: Any, seed: int) -> Iterator[None]:
    """Deterministically seed CPU RNG without mutating accelerator (CUDA/MPS) RNG state."""
    saved = torch.random.get_rng_state()
    try:
        torch.random.manual_seed(seed)
        yield
    finally:
        torch.random.set_rng_state(saved)


def own_np(tensor: Any) -> NDArray[Any]:
    """Copy a PyTorch tensor onto an owned contiguous NumPy array (preserving float64)."""
    t = tensor.detach().cpu()
    if str(t.dtype) == "torch.float64":
        return np.array(t.numpy(), dtype=np.float64, copy=True)
    return np.array(t.float().numpy(), dtype=np.float32, copy=True)


def extract_state_slots(state_obj: Any) -> list[tuple[int, Any]]:
    """Extract all `(slot_key, tensor)` pairs from a layer state dict or direct tensor."""
    if state_obj is None:
        return []
    if isinstance(state_obj, dict):
        return [(int(k), v) for k, v in sorted(state_obj.items()) if v is not None]
    if isinstance(state_obj, list):
        return [(i, v) for i, v in enumerate(state_obj) if v is not None]
    return [(0, state_obj)]
