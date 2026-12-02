"""Phase 5 multi-repeat performance & resource benchmark suite for native CUDA v4.3.2."""

from __future__ import annotations

import ctypes
import json
import os
import resource
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any
from unittest.mock import patch

import numpy as np

import py21cmfast as p21
from py21cmfast.c_21cmfast import ffi, lib
from py21cmfast.drivers._global_initialization import (
    _GlobalInitManagerSingleton as manager,
)
from py21cmfast.lightconers import RectilinearLightconer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

FIELDS = (
    "brightness_temp",
    "neutral_fraction",
    "xray_ionised_fraction",
    "kinetic_temp_neutral",
    "spin_temperature",
    "cumulative_recombinations",
)

STAT_FIELDS = (
    "compiled",
    "enabled",
    "device_id",
    "sm_count",
    "free_mem_bytes",
    "total_mem_bytes",
    "mempool_alloc_calls",
    "mempool_free_calls",
    "mempool_bytes_allocated",
    "cufft_plan_hits",
    "cufft_plan_misses",
    "cufft_plan_evictions",
    "cufft_exec_r2c",
    "cufft_exec_c2r",
    "cufft_exec_c2c",
    "registry_hits",
    "registry_misses",
    "registry_invalidations",
    "registry_h2d_bytes",
    "registry_d2h_bytes",
    "ic_runs",
    "perturb_runs",
    "emissivity_runs",
    "radiation_setup_runs",
    "radiation_update_runs",
    "spin_temp_runs",
    "ionization_runs",
    "brightness_runs",
    "halo_dexm_runs",
    "halo_sampler_runs",
    "halo_perturb_runs",
    "dndm_table_runs",
)


def _snapshot_stats() -> dict[str, int]:
    st = ffi.new("P21CudaStats *")
    lib.p21_cuda_get_stats(st)
    return {k: int(getattr(st, k)) for k in STAT_FIELDS}


def _vram_used_mib() -> float:
    cudart = ctypes.CDLL("libcudart.so.12")
    cudart.cudaMemGetInfo.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    free_b, tot_b = ctypes.c_size_t(), ctypes.c_size_t()
    if cudart.cudaMemGetInfo(ctypes.byref(free_b), ctypes.byref(tot_b)) == 0:
        return float((tot_b.value - free_b.value) / (1024**2))
    return 0.0


def _rss_mib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)


def _run_once(
    *,
    tag: str,
    inputs: p21.InputParameters,
    lightconer: RectilinearLightconer,
    use_cuda: bool,
    fast_halo_sampler: bool,
    cold_cuda: bool,
    work_dir: Path,
) -> dict[str, Any]:
    run_dir = work_dir / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    h5_path = run_dir / "lc.h5"

    manager.free()
    if cold_cuda:
        lib.p21_cuda_cleanup()
    else:
        lib.p21_cuda_registry_clear()
    lib.p21_cuda_reset_stats()

    vram_before = _vram_used_mib() if use_cuda else 0.0
    with p21.config.use(
        USE_CUDA=use_cuda,
        CUDA_FAST_HALO_SAMPLER=fast_halo_sampler,
        direc=str(run_dir / "cache"),
    ):
        t0 = perf_counter()
        ics = p21.compute_initial_conditions(inputs=inputs, regenerate=True, write=False)
        t_ic = perf_counter() - t0
        t1 = perf_counter()
        lc = p21.run_lightcone(
            inputs=inputs,
            initial_conditions=ics,
            lightconer=lightconer,
            regenerate=True,
            write=False,
        )
        t_lc = perf_counter() - t1
        t_compute = perf_counter() - t0
        lc.save(h5_path)
        t_total = perf_counter() - t0
        vram_after = _vram_used_mib() if use_cuda else 0.0
        stats = _snapshot_stats()

    del ics, lc
    h5_path.unlink(missing_ok=True)
    for p in (run_dir / "cache").glob("*"):
        p.unlink(missing_ok=True)

    return {
        "tag": tag,
        "use_cuda": use_cuda,
        "fast_halo_sampler": fast_halo_sampler,
        "cold_cuda": cold_cuda,
        "n_threads": int(inputs.simulation_options.N_THREADS),
        "ic_seconds": float(t_ic),
        "lightcone_seconds": float(t_lc),
        "compute_seconds": float(t_compute),
        "total_with_save_seconds": float(t_total),
        "vram_used_MiB": float(vram_after),
        "vram_delta_MiB": float(vram_after - vram_before),
        "cpu_max_rss_MiB": _rss_mib(),
        "cuda_stats": stats,
    }


def _agg(runs: list[dict[str, Any]]) -> dict[str, Any]:
    def _s(key: str) -> dict[str, float]:
        v = np.array([r[key] for r in runs], dtype=np.float64)
        q25, q75 = np.percentile(v, [25, 75])
        return {
            "median": float(np.median(v)),
            "iqr": float(q75 - q25),
            "mean": float(np.mean(v)),
            "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
            "min": float(np.min(v)),
            "max": float(np.max(v)),
        }

    return {
        "repeats": len(runs),
        "ic_seconds": _s("ic_seconds"),
        "lightcone_seconds": _s("lightcone_seconds"),
        "compute_seconds": _s("compute_seconds"),
        "total_with_save_seconds": _s("total_with_save_seconds"),
        "vram_used_MiB_max": float(max(r["vram_used_MiB"] for r in runs)),
        "cpu_max_rss_MiB": float(max(r["cpu_max_rss_MiB"] for r in runs)),
        "representative_cuda_stats": runs[-1]["cuda_stats"],
        "runs": runs,
    }


def _make_e_integral_192(n_threads: int) -> tuple[p21.InputParameters, RectilinearLightconer]:
    from tests import produce_integration_test_data as official

    with patch.object(official, "SEED", 424242):
        inputs = official.get_all_options_struct(
            6,
            lc=True,
            DIM=192,
            HII_DIM=64,
            BOX_LEN=200,
            N_THREADS=n_threads,
            KEEP_3D_VELOCITIES=True,
            PERTURB_ON_HIGH_RES=True,
            SMOOTH_EVOLVED_DENSITY_FIELD=True,
            USE_TS_FLUCT=True,
            RECOMB_MODEL="inhomogeneous",
        )["inputs"]
    lc = RectilinearLightconer.between_redshifts(
        min_redshift=6, max_redshift=15, quantities=FIELDS, resolution=inputs.simulation_options.cell_size
    )
    return inputs, lc


def _make_e_integral_large(dim: int, hii_dim: int, box_len: float, n_threads: int, zmin: float = 6.0, zmax: float = 30.0, step: float = 1.05) -> tuple[p21.InputParameters, RectilinearLightconer]:
    base = p21.InputParameters(random_seed=424242).with_logspaced_redshifts(zmin=zmin, zmax=35.0, step=step)
    inputs = p21.InputParameters(random_seed=424242, node_redshifts=list(base.node_redshifts)).evolve_input_structs(
        DIM=dim,
        HII_DIM=hii_dim,
        BOX_LEN=box_len,
        N_THREADS=n_threads,
        Z_HEAT_MAX=35.0,
        ZPRIME_STEP_FACTOR=step,
        SOURCE_MODEL="E-INTEGRAL",
        USE_EXP_FILTER=False,
        CELL_RECOMB=False,
        USE_TS_FLUCT=True,
        USE_UPPER_STELLAR_TURNOVER=False,
        RECOMB_MODEL="inhomogeneous",
        R_BUBBLE_MAX=50.0,
    )
    lc = RectilinearLightconer.between_redshifts(
        min_redshift=zmin, max_redshift=zmax, quantities=FIELDS, resolution=inputs.simulation_options.cell_size, cosmo=inputs.cosmo_params.cosmo
    )
    return inputs, lc


def _make_l_integral_192(n_threads: int) -> tuple[p21.InputParameters, RectilinearLightconer]:
    base = p21.InputParameters(random_seed=424242).with_logspaced_redshifts(zmin=7.5, zmax=15.0, step=1.08)
    nodes = list(base.node_redshifts[:10])
    inputs = p21.InputParameters(random_seed=424242, node_redshifts=nodes).evolve_input_structs(
        DIM=192, HII_DIM=64, BOX_LEN=200.0, N_THREADS=n_threads, Z_HEAT_MAX=15.0,
        SOURCE_MODEL="L-INTEGRAL", USE_UPPER_STELLAR_TURNOVER=False, USE_TS_FLUCT=True,
        USE_METALLICITY=True, RECOMB_MODEL="inhomogeneous", R_BUBBLE_MAX=50.0,
    )
    lc = RectilinearLightconer.between_redshifts(
        min_redshift=float(nodes[-1]) + 0.1, max_redshift=float(nodes[0]) - 0.1,
        quantities=FIELDS, resolution=inputs.simulation_options.cell_size, cosmo=inputs.cosmo_params.cosmo,
    )
    return inputs, lc


def _make_dexm_96(n_threads: int) -> tuple[p21.InputParameters, RectilinearLightconer]:
    nodes = [10.0, 9.0, 8.0]
    inputs = p21.InputParameters(random_seed=424242, node_redshifts=nodes).evolve_input_structs(
        DIM=96, HII_DIM=32, BOX_LEN=84.0, N_THREADS=n_threads, Z_HEAT_MAX=10.0,
        SOURCE_MODEL="DEXM-ESF", USE_EXP_FILTER=False, CELL_RECOMB=False, DEXM_OPTIMIZE=True, USE_TS_FLUCT=True,
        USE_UPPER_STELLAR_TURNOVER=True, RECOMB_MODEL="inhomogeneous", R_BUBBLE_MAX=40.0,
    )
    lc = RectilinearLightconer.between_redshifts(
        min_redshift=8.1, max_redshift=9.9,
        quantities=("brightness_temp", "neutral_fraction", "spin_temperature"),
        resolution=inputs.simulation_options.cell_size, cosmo=inputs.cosmo_params.cosmo,
    )
    return inputs, lc


def _make_chmf_96(n_threads: int) -> tuple[p21.InputParameters, RectilinearLightconer]:
    nodes = [11.5, 11.0, 10.5, 10.0, 9.5]
    inputs = p21.InputParameters(random_seed=81033, node_redshifts=nodes).evolve_input_structs(
        SOURCE_MODEL="CHMF-SAMPLER", USE_UPPER_STELLAR_TURNOVER=True, DIM=96, HII_DIM=32, BOX_LEN=84.0,
        N_THREADS=n_threads, USE_TS_FLUCT=True, RECOMB_MODEL="inhomogeneous", R_BUBBLE_MAX=50.0,
        HII_FILTER="spherical-tophat", USE_EXP_FILTER=True, CELL_RECOMB=True, USE_METALLICITY=True, Z_HEAT_MAX=11.5,
    )
    lc = RectilinearLightconer.between_redshifts(
        min_redshift=9.6, max_redshift=11.3, quantities=FIELDS,
        resolution=inputs.simulation_options.cell_size, cosmo=inputs.cosmo_params.cosmo,
    )
    return inputs, lc


def _make_mcg_minihalos_192(n_threads: int) -> tuple[p21.InputParameters, RectilinearLightconer]:
    base = p21.InputParameters(random_seed=424242).with_logspaced_redshifts(zmin=10.0, zmax=18.0, step=1.08)
    nodes = list(base.node_redshifts[:10])
    inputs = p21.InputParameters(random_seed=424242, node_redshifts=nodes).evolve_input_structs(
        DIM=192, HII_DIM=64, BOX_LEN=200.0, N_THREADS=n_threads, Z_HEAT_MAX=18.0,
        SOURCE_MODEL="E-INTEGRAL", USE_EXP_FILTER=False, CELL_RECOMB=False, USE_UPPER_STELLAR_TURNOVER=False, POWER_SPECTRUM="CLASS", V_CB_MODEL="FLUCTS",
        USE_MCGS=True, USE_TS_FLUCT=True, USE_REIONIZATION_PHOTOHEATING_FEEDBACK=True,
        RECOMB_MODEL="inhomogeneous", R_BUBBLE_MAX=50.0, M_TURN_STELLAR_FEEDBACK=5.0,
    )
    lc = RectilinearLightconer.between_redshifts(
        min_redshift=float(nodes[-1]) + 0.1, max_redshift=float(nodes[0]) - 0.1,
        quantities=FIELDS, resolution=inputs.simulation_options.cell_size, cosmo=inputs.cosmo_params.cosmo,
    )
    return inputs, lc


def _bench_suite(name: str, make_fn, configs: list[tuple[str, bool, bool, int, bool, int]], work_dir: Path) -> dict[str, Any]:
    print(f"[BENCH] Starting {name}...", flush=True)
    res: dict[str, Any] = {}
    for label, use_cuda, fast_sampler, n_threads, cold_first, reps in configs:
        inp, lc = make_fn(n_threads)
        if cold_first and use_cuda:
            cold_rec = _run_once(
                tag=f"{name}_{label}_cold", inputs=inp, lightconer=lc,
                use_cuda=True, fast_halo_sampler=fast_sampler, cold_cuda=True, work_dir=work_dir,
            )
            res[f"{label}_cold"] = cold_rec
        else:
            # Brief warmup before warm timing if GPU
            if use_cuda:
                _ = _run_once(
                    tag=f"{name}_{label}_warm0", inputs=inp, lightconer=lc,
                    use_cuda=True, fast_halo_sampler=fast_sampler, cold_cuda=False, work_dir=work_dir,
                )
        warm_runs = []
        for r in range(reps):
            warm_runs.append(
                _run_once(
                    tag=f"{name}_{label}_r{r}", inputs=inp, lightconer=lc,
                    use_cuda=use_cuda, fast_halo_sampler=fast_sampler, cold_cuda=False, work_dir=work_dir,
                )
            )
        res[label] = _agg(warm_runs)
        print(f"  {name}.{label}: median total = {res[label]['total_with_save_seconds']['median']:.3f}s", flush=True)
    return res


def _code_sha() -> str:
    env_sha = os.environ.get("P21_CODE_SHA", "").strip()
    if env_sha:
        return env_sha
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main() -> None:
    out_path = Path(
        os.environ.get("P21_BENCH_OUT", "reports/upstream-validation/benchmarks/native_cuda_benchmarks.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    assert lib.p21_cuda_is_compiled() == 1 and lib.p21_cuda_is_available() == 1

    suites_filter_raw = os.environ.get("P21_BENCH_SUITES", "").strip()
    suites_filter = {s.strip() for s in suites_filter_raw.split(",") if s.strip()} if suites_filter_raw else None

    results: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "code_sha": _code_sha(),
        "suites": {},
    }
    if os.environ.get("P21_BENCH_RESUME") == "1" and out_path.exists():
        results = json.loads(out_path.read_text())
        results["code_sha"] = _code_sha()
        results["resumed_at"] = datetime.now(UTC).isoformat()

    def _flush() -> None:
        out_path.write_text(json.dumps(results, indent=2) + "\n")

    def _run_if_missing(suite_key: str, *args) -> None:
        if suites_filter is not None and suite_key not in suites_filter:
            return
        if suite_key in results.get("suites", {}):
            print(f"[BENCH] Skipping already-completed {suite_key}", flush=True)
            return
        results["suites"][suite_key] = _bench_suite(*args)
        _flush()

    with tempfile.TemporaryDirectory(prefix="p21_up_bench_") as td:
        wd = Path(td)
        _run_if_missing(
            "e_integral_192",
            "e192", _make_e_integral_192,
            [
                ("cuda_t2", True, False, 2, True, 5),
                ("cuda_t8", True, False, 8, False, 5),
                ("cpu_t1", False, False, 1, False, 3),
                ("cpu_t8", False, False, 8, False, 5),
                ("cpu_t16", False, False, 16, False, 5),
                ("cpu_t32", False, False, 32, False, 5),
            ], wd,
        )
        _run_if_missing(
            "e_integral_384",
            "e384", lambda nt: _make_e_integral_large(384, 128, 300.0, nt),
            [
                ("cuda_t8", True, False, 8, True, 3),
                ("cpu_t8", False, False, 8, False, 3),
                ("cpu_t16", False, False, 16, False, 3),
                ("cpu_t32", False, False, 32, False, 3),
            ], wd,
        )
        _run_if_missing(
            "l_integral_192",
            "l192", _make_l_integral_192,
            [
                ("cuda_t8", True, False, 8, True, 5),
                ("cpu_t8", False, False, 8, False, 5),
                ("cpu_t16", False, False, 16, False, 5),
            ], wd,
        )
        _run_if_missing(
            "dexm_esf_96",
            "dexm96", _make_dexm_96,
            [
                ("cuda_t8", True, False, 8, True, 5),
                ("cpu_t8", False, False, 8, False, 5),
                ("cpu_t16", False, False, 16, False, 5),
            ], wd,
        )
        _run_if_missing(
            "chmf_sampler_96",
            "chmf96", _make_chmf_96,
            [
                ("cuda_gsl_t8", True, False, 8, True, 5),
                ("cuda_philox_t8", True, True, 8, True, 5),
                ("cpu_t8", False, False, 8, False, 5),
                ("cpu_t16", False, False, 16, False, 5),
            ], wd,
        )
        _run_if_missing(
            "mcg_minihalos_192",
            "mcg192", _make_mcg_minihalos_192,
            [
                ("cuda_t8", True, False, 8, True, 5),
                ("cpu_t8", False, False, 8, False, 5),
                ("cpu_t16", False, False, 16, False, 5),
            ], wd,
        )
        # 768^3 / 256^3 (10-node lightcone probe first, then 3 repeats if safe)
        if (suites_filter is None or "e_integral_768_probe10" in suites_filter) and (
            "e_integral_768_probe10" not in results.get("suites", {})
        ):
            try:
                results["suites"]["e_integral_768_probe10"] = _bench_suite(
                    "e768", lambda nt: _make_e_integral_large(768, 256, 600.0, nt, zmin=6.0, zmax=15.0, step=1.10),
                    [
                        ("cuda_t16", True, False, 16, True, 3),
                        ("cpu_t32", False, False, 32, False, 3),
                    ], wd,
                )
            except Exception as exc:  # noqa: BLE001
                results["suites"]["e_integral_768_probe10"] = {"status": "BLOCKED", "error": repr(exc)}

    _flush()
    print(f"BENCHMARKS_DONE wrote {out_path}")


if __name__ == "__main__":
    main()
