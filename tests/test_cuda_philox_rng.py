"""Pytest wrapper for Phase 2 Philox4x32-10 RNG validation."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from py21cmfast.c_21cmfast import lib

requires_cuda_runtime = pytest.mark.skipif(
    lib.p21_cuda_is_compiled() == 0 or lib.p21_cuda_is_available() == 0,
    reason="Native CUDA runtime is not compiled or no CUDA device is available.",
)


@requires_cuda_runtime
def test_p21_philox_kat_streams_carries_and_geometry() -> None:
    """Validate P21PhiloxRng against Random123 KATs, carries, wraparound, and launch geometry."""
    from devel.run_philox_validation import (
        compile_harness,
        test_kats,
        test_repro_streams_carries_geometry,
    )

    with tempfile.TemporaryDirectory(prefix="p21_philox_pytest_") as td:
        cdll, _ = compile_harness(Path(td))
        kats = test_kats(cdll)
        assert kats["status"] == "PASS", kats
        streams = test_repro_streams_carries_geometry(cdll)
        assert streams["status"] == "PASS", streams
