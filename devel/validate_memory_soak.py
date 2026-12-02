"""Phase 4 100-iteration memory soak test distinguishing pool retention, cuFFT cache, and leaks."""

from __future__ import annotations

import ctypes
import json
import os
import resource
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import py21cmfast as p21
from py21cmfast.c_21cmfast import ffi, lib
from py21cmfast.drivers._global_initialization import (
    _GlobalInitManagerSingleton as manager,
)
from py21cmfast.lightconers import RectilinearLightconer


class _CudaMemPoolHelper:
    """Direct ctypes wrapper for cudaMemGetInfo and cudaMemPoolGetAttribute."""

    # CUDA 12.6 cudaMemPoolAttr enum (driver_types.h):
    # ReservedMemCurrent=0x5, ReservedMemHigh=0x6, UsedMemCurrent=0x7, UsedMemHigh=0x8
    ATTR_RESERVED_CURRENT = 0x5
    ATTR_RESERVED_HIGH = 0x6
    ATTR_USED_CURRENT = 0x7
    ATTR_USED_HIGH = 0x8

    def __init__(self) -> None:
        self.cudart = ctypes.CDLL("libcudart.so.12")
        self.cudart.cudaMemGetInfo.argtypes = [
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self.cudart.cudaDeviceGetDefaultMemPool.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
        ]
        self.cudart.cudaMemPoolGetAttribute.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint64),
        ]

    def snapshot(self, dev: int = 0) -> dict[str, int]:
        free_b = ctypes.c_size_t()
        tot_b = ctypes.c_size_t()
        self.cudart.cudaMemGetInfo(ctypes.byref(free_b), ctypes.byref(tot_b))
        pool = ctypes.c_void_p()
        rc = self.cudart.cudaDeviceGetDefaultMemPool(ctypes.byref(pool), dev)
        res_cur = ctypes.c_uint64()
        res_hi = ctypes.c_uint64()
        used_cur = ctypes.c_uint64()
        used_hi = ctypes.c_uint64()
        if rc == 0 and pool.value:
            self.cudart.cudaMemPoolGetAttribute(pool, self.ATTR_RESERVED_CURRENT, ctypes.byref(res_cur))
            self.cudart.cudaMemPoolGetAttribute(pool, self.ATTR_RESERVED_HIGH, ctypes.byref(res_hi))
            self.cudart.cudaMemPoolGetAttribute(pool, self.ATTR_USED_CURRENT, ctypes.byref(used_cur))
            self.cudart.cudaMemPoolGetAttribute(pool, self.ATTR_USED_HIGH, ctypes.byref(used_hi))
        return {
            "vram_free_bytes": int(free_b.value),
            "vram_total_bytes": int(tot_b.value),
            "vram_used_bytes": int(tot_b.value - free_b.value),
            "pool_reserved_current_bytes": int(res_cur.value),
            "pool_reserved_high_bytes": int(res_hi.value),
            "pool_used_current_bytes": int(used_cur.value),
            "pool_used_high_bytes": int(used_hi.value),
        }


def _stats_dict() -> dict[str, int]:
    st = ffi.new("P21CudaStats *")
    lib.p21_cuda_get_stats(st)
    return {
        "mempool_alloc_calls": int(st.mempool_alloc_calls),
        "mempool_free_calls": int(st.mempool_free_calls),
        "mempool_bytes_allocated": int(st.mempool_bytes_allocated),
        "cufft_plan_hits": int(st.cufft_plan_hits),
        "cufft_plan_misses": int(st.cufft_plan_misses),
        "cufft_plan_evictions": int(st.cufft_plan_evictions),
        "registry_hits": int(st.registry_hits),
        "registry_misses": int(st.registry_misses),
        "registry_invalidations": int(st.registry_invalidations),
    }


def _code_sha() -> str:
    env_sha = os.environ.get("P21_CODE_SHA", "").strip()
    if env_sha:
        return env_sha
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main() -> None:
    n_iters = int(os.environ.get("P21_SOAK_ITERS", "100"))
    out_path = Path(
        os.environ.get(
            "P21_SOAK_OUT", "reports/upstream-validation/memory/soak_100_iters.json"
        )
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    assert lib.p21_cuda_is_compiled() == 1 and lib.p21_cuda_is_available() == 1

    mem = _CudaMemPoolHelper()
    lib.p21_cuda_cleanup()
    lib.p21_cuda_reset_stats()

    # Trigger lazy CUDA init on a tiny call to capture clean initialized baseline
    with tempfile.TemporaryDirectory(prefix="p21_soak_") as td:
        work = Path(td)
        base_inputs = p21.InputParameters(
            random_seed=4200, node_redshifts=[11.0, 10.0, 9.0]
        ).evolve_input_structs(
            DIM=48,
            HII_DIM=16,
            BOX_LEN=150.0,
            N_THREADS=2,
            USE_TS_FLUCT=True,
            RECOMB_MODEL="inhomogeneous",
            R_BUBBLE_MAX=50.0,
            Z_HEAT_MAX=11.0,
        )
        lc_spec = RectilinearLightconer.between_redshifts(
            min_redshift=9.1,
            max_redshift=10.9,
            quantities=("brightness_temp", "neutral_fraction", "spin_temperature"),
            resolution=base_inputs.simulation_options.cell_size,
        )

        # Warm init
        with p21.config.use(USE_CUDA=True, direc=str(work / "init")):
            _ = p21.run_lightcone(inputs=base_inputs, lightconer=lc_spec, regenerate=True, write=False)
        lib.p21_cuda_cleanup()
        baseline_mem = mem.snapshot(0)
        baseline_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

        history: list[dict[str, Any]] = []
        for it in range(1, n_iters + 1):
            use_chmf = (it % 2 == 0)
            if use_chmf:
                inp = p21.InputParameters(
                    random_seed=5000 + it, node_redshifts=[11.0, 10.0, 9.5]
                ).evolve_input_structs(
                    DIM=48,
                    HII_DIM=16,
                    BOX_LEN=150.0,
                    N_THREADS=2,
                    SOURCE_MODEL="CHMF-SAMPLER",
                    SAMPLER_MIN_MASS=5e8,
                    USE_TS_FLUCT=False,
                    RECOMB_MODEL="none",
                )
                lcs = RectilinearLightconer.between_redshifts(
                    min_redshift=9.6,
                    max_redshift=10.9,
                    quantities=("brightness_temp", "neutral_fraction"),
                    resolution=inp.simulation_options.cell_size,
                )
            else:
                inp = base_inputs.clone(random_seed=5000 + it)
                lcs = lc_spec

            cache_dir = work / f"it_{it}"
            with p21.config.use(
                USE_CUDA=True,
                CUDA_FAST_HALO_SAMPLER=use_chmf,
                direc=str(cache_dir),
            ):
                _ = p21.run_lightcone(inputs=inp, lightconer=lcs, regenerate=True, write=False)
            manager.free()
            for p in cache_dir.glob("*"):
                p.unlink(missing_ok=True)
            if cache_dir.exists():
                cache_dir.rmdir()

            snap = mem.snapshot(0)
            st = _stats_dict()
            rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            rec = {
                "iter": it,
                "mode": "CHMF-SAMPLER+Philox" if use_chmf else "L-INTEGRAL",
                "rss_kb": int(rss_kb),
                **snap,
                **st,
            }
            if it in (50, n_iters):
                lib.p21_cuda_registry_clear()
                snap_reg = mem.snapshot(0)
                st_reg = _stats_dict()
                lib.p21_cuda_cleanup()
                snap_clean = mem.snapshot(0)
                st_clean = _stats_dict()
                rec["after_registry_clear"] = snap_reg
                rec["after_registry_clear_stats"] = st_reg
                rec["after_full_cleanup"] = snap_clean
                rec["after_full_cleanup_stats"] = st_clean
            history.append(rec)

    final_clean = history[-1]["after_full_cleanup"]
    final_clean_stats = history[-1]["after_full_cleanup_stats"]
    vram_vals = [h["vram_used_bytes"] for h in history]
    used_pool_vals = [h["pool_used_current_bytes"] for h in history]
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "code_sha": _code_sha(),
        "n_iters": n_iters,
        "baseline_after_cleanup": baseline_mem,
        "baseline_rss_kb": int(baseline_rss_kb),
        "summary": {
            "peak_vram_used_MiB": float(max(vram_vals) / (1024**2)),
            "peak_pool_used_high_MiB": float(history[-1]["pool_used_high_bytes"] / (1024**2)),
            "peak_pool_reserved_high_MiB": float(history[-1]["pool_reserved_high_bytes"] / (1024**2)),
            "max_active_pool_used_between_cleanups_MiB": float(max(used_pool_vals) / (1024**2)),
            "final_after_cleanup_pool_used_bytes": int(final_clean["pool_used_current_bytes"]),
            "final_after_cleanup_pool_reserved_bytes": int(final_clean["pool_reserved_current_bytes"]),
            "final_after_cleanup_vram_delta_bytes": int(
                final_clean["vram_used_bytes"] - baseline_mem["vram_used_bytes"]
            ),
            "final_rss_growth_MiB": float((history[-1]["rss_kb"] - baseline_rss_kb) / 1024.0),
            "total_alloc_calls": int(final_clean_stats["mempool_alloc_calls"]),
            "total_free_calls": int(final_clean_stats["mempool_free_calls"]),
            "pre_cleanup_alloc_minus_free": int(
                history[-1]["mempool_alloc_calls"] - history[-1]["mempool_free_calls"]
            ),
            "post_cleanup_alloc_minus_free": int(
                final_clean_stats["mempool_alloc_calls"] - final_clean_stats["mempool_free_calls"]
            ),
        },
        "iterations": history,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"SOAK_DONE wrote {out_path} summary={json.dumps(payload['summary'])}")


if __name__ == "__main__":
    main()
