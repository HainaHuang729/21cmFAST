"""Phase 4 CUDA memory safety, residency, ABA, cuFFT cache, and multiprocessing tests."""

from __future__ import annotations

import ctypes
import gc
import multiprocessing as mp
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import py21cmfast as p21
from py21cmfast.c_21cmfast import ffi, lib
from py21cmfast.drivers.single_field import setup_radiation_fields
from py21cmfast.lightconers import RectilinearLightconer

requires_cuda_runtime = pytest.mark.skipif(
    lib.p21_cuda_is_compiled() == 0 or lib.p21_cuda_is_available() == 0,
    reason="Native CUDA runtime is not compiled or no CUDA device is available.",
)


def _get_stats() -> Any:
    st = ffi.new("P21CudaStats *")
    lib.p21_cuda_get_stats(st)
    return st


def _make_small_inputs(
    *,
    seed: int = 3301,
    dim: int = 32,
    hii_dim: int = 16,
    box_len: float = 160.0,
    ncf: float = 1.0,
    omm: float = 0.31,
    f_star10: float = -1.3,
    recomb_model: str = "inhomogeneous",
    hii_filter: str = "spherical-tophat",
    source_model: str = "E-INTEGRAL",
    use_ts_fluct: bool = True,
) -> p21.InputParameters:
    base = p21.InputParameters(random_seed=seed).with_logspaced_redshifts(
        zmin=8.0, zmax=18.0, step=1.2
    )
    return base.evolve_input_structs(
        DIM=dim,
        HII_DIM=hii_dim,
        BOX_LEN=box_len,
        NON_CUBIC_FACTOR=ncf,
        N_THREADS=2,
        OMm=omm,
        F_STAR10=f_star10,
        F_STAR10_ACG=f_star10,
        SOURCE_MODEL=source_model,
        USE_EXP_FILTER=False,
        CELL_RECOMB=(recomb_model != "none"),
        USE_UPPER_STELLAR_TURNOVER=False,
        USE_TS_FLUCT=use_ts_fluct,
        RECOMB_MODEL=recomb_model,
        HII_FILTER=hii_filter,
        R_BUBBLE_MAX=50.0,
        Z_HEAT_MAX=18.0,
    )


@requires_cuda_runtime
def test_inplace_host_mutation_and_aba_pointer_reuse(tmp_path: Path) -> None:
    """Verify content-hash residency detects in-place mutations and ABA pointer reuse."""
    inputs = _make_small_inputs(seed=4101)
    lib.p21_cuda_cleanup()
    lib.p21_cuda_reset_stats()

    with p21.config.use(USE_CUDA=True, direc=str(tmp_path / "gpu")):
        ic = p21.compute_initial_conditions(inputs=inputs, regenerate=True, write=False)
        pt1 = p21.perturb_field(
            redshift=10.0, inputs=inputs, initial_conditions=ic, regenerate=True, write=False
        )
        # Mutate IC arrays in-place without calling p21_cuda_invalidate_host_ptr
        ic.lowres_vx[:] *= -1.0
        ic.hires_density[2, 3, 4] += 3.0
        inv_before = _get_stats().registry_invalidations
        pt_gpu_mut = p21.perturb_field(
            redshift=10.0, inputs=inputs, initial_conditions=ic, regenerate=True, write=False
        )
        assert _get_stats().registry_invalidations > inv_before

    with p21.config.use(USE_CUDA=False, direc=str(tmp_path / "cpu")):
        pt_cpu_mut = p21.perturb_field(
            redshift=10.0, inputs=inputs, initial_conditions=ic, regenerate=True, write=False
        )

    assert not np.allclose(pt_gpu_mut.density, pt1.density)
    np.testing.assert_allclose(pt_gpu_mut.density, pt_cpu_mut.density, rtol=5e-4, atol=5e-4)

    # Explicit ABA pointer-reuse test: allocate two numpy arrays at exact same virtual address
    # (or copy new contents into same buffer without invalidation).
    arr_addr = ic.hires_density.ctypes.data
    saved = ic.hires_density.copy()
    with p21.config.use(USE_CUDA=True, direc=str(tmp_path / "aba")):
        _ = p21.perturb_field(
            redshift=9.0, inputs=inputs, initial_conditions=ic, regenerate=True, write=False
        )
        # Restore original data at exact same pointer address
        np.copyto(ic.hires_density, saved)
        assert ic.hires_density.ctypes.data == arr_addr
        pt_aba_gpu = p21.perturb_field(
            redshift=9.0, inputs=inputs, initial_conditions=ic, regenerate=True, write=False
        )
    with p21.config.use(USE_CUDA=False, direc=str(tmp_path / "aba_cpu")):
        pt_aba_cpu = p21.perturb_field(
            redshift=9.0, inputs=inputs, initial_conditions=ic, regenerate=True, write=False
        )
    np.testing.assert_allclose(pt_aba_gpu.density, pt_aba_cpu.density, rtol=5e-4, atol=5e-4)


@requires_cuda_runtime
def test_rad_setup_reuse_after_cpu_mutation(tmp_path: Path) -> None:
    """Verify reused RadiationFieldsSetup updated on CPU does not serve stale GPU cache."""
    inputs = _make_small_inputs(seed=4102)
    zs = sorted((float(z) for z in inputs.node_redshifts), reverse=True)
    z0, z1, z2 = zs[0], zs[1], zs[2]

    with p21.config.use(USE_CUDA=True, direc=str(tmp_path / "prep")):
        ic = p21.compute_initial_conditions(inputs=inputs, regenerate=True, write=False)
        pf1 = p21.perturb_field(redshift=z1, inputs=inputs, initial_conditions=ic, write=False)
        pf2 = p21.perturb_field(redshift=z2, inputs=inputs, initial_conditions=ic, write=False)
        ef1 = p21.compute_emissivity_fields(
            redshift=z1, perturbed_field=pf1, initial_conditions=ic, inputs=inputs, write=False
        )
        ef2 = p21.compute_emissivity_fields(
            redshift=z2, perturbed_field=pf2, initial_conditions=ic, inputs=inputs, write=False
        )

    rng = np.random.default_rng(7)
    ts1 = p21.TsBox.new(inputs=inputs, redshift=z0)
    ts1.set("xray_ionised_fraction", rng.uniform(1e-4, 2e-3, size=(16, 16, 16)).astype(np.float32))
    ts2 = p21.TsBox.new(inputs=inputs, redshift=z1)
    ts2.set("xray_ionised_fraction", rng.uniform(5e-2, 2e-1, size=(16, 16, 16)).astype(np.float32))

    # Step 1: Populate g_setup_cache on GPU at z1 with ts1
    with p21.config.use(USE_CUDA=True, direc=str(tmp_path / "gpu1")):
        rad_setup = setup_radiation_fields(
            emissivity_fields_list=[ef1], redshift=z1, previous_spin_temp=ts1
        )
        _ = p21.compute_radiation_fields(
            redshift=z1,
            emissivity_fields_list=[ef1],
            perturbed_field=pf1,
            previous_spin_temp=ts1,
            rad_setup=rad_setup,
            regenerate=True,
            write=False,
        )

    # Step 2: Reuse the SAME rad_setup object on CPU at z2 with ts2 (same host pointers!)
    with p21.config.use(USE_CUDA=False, direc=str(tmp_path / "cpu2")):
        rad_setup = setup_radiation_fields(
            emissivity_fields_list=[ef1, ef2],
            redshift=z2,
            previous_rad_setup=rad_setup,
            previous_spin_temp=ts2,
        )
        cpu_rad2 = p21.compute_radiation_fields(
            redshift=z2,
            emissivity_fields_list=[ef1, ef2],
            perturbed_field=pf2,
            previous_spin_temp=ts2,
            rad_setup=rad_setup,
            regenerate=True,
            write=False,
        )

    # Step 3: Run compute_radiation_fields on GPU reusing that CPU-updated rad_setup
    with p21.config.use(USE_CUDA=True, direc=str(tmp_path / "gpu2")):
        gpu_rad2 = p21.compute_radiation_fields(
            redshift=z2,
            emissivity_fields_list=[ef1, ef2],
            perturbed_field=pf2,
            previous_spin_temp=ts2,
            rad_setup=rad_setup,
            regenerate=True,
            write=False,
        )

    assert list(cpu_rad2.arrays), "Expected non-empty RadiationFields arrays"
    for key in cpu_rad2.arrays:
        np.testing.assert_allclose(
            gpu_rad2.get(key),
            cpu_rad2.get(key),
            rtol=2e-3,
            atol=1e-12,
            err_msg=f"Stale rad_setup cache detected on {key}",
        )

    # Step 4: Mutate rad_setup arrays in-place at the exact same host pointers
    rad_setup.freq_int_ion_tbl[:] *= 2.5
    rad_setup.freq_int_lya_tbl[:] *= 1.5
    with p21.config.use(USE_CUDA=False, direc=str(tmp_path / "cpu2_inplace")):
        cpu_rad2_mut = p21.compute_radiation_fields(
            redshift=z2,
            emissivity_fields_list=[ef1, ef2],
            perturbed_field=pf2,
            previous_spin_temp=ts2,
            rad_setup=rad_setup,
            regenerate=True,
            write=False,
        )
    with p21.config.use(USE_CUDA=True, direc=str(tmp_path / "gpu2_inplace")):
        gpu_rad2_mut = p21.compute_radiation_fields(
            redshift=z2,
            emissivity_fields_list=[ef1, ef2],
            perturbed_field=pf2,
            previous_spin_temp=ts2,
            rad_setup=rad_setup,
            regenerate=True,
            write=False,
        )
    for key in cpu_rad2_mut.arrays:
        np.testing.assert_allclose(
            gpu_rad2_mut.get(key),
            cpu_rad2_mut.get(key),
            rtol=2e-3,
            atol=1e-12,
            err_msg=f"Stale rad_setup cache after in-place host mutation on {key}",
        )


@requires_cuda_runtime
def test_parameter_sweeps_cpu_gpu_alternation_and_cleanup(tmp_path: Path) -> None:
    """Verify consecutive cosmo/astro parameter changes, CPU/GPU alternation, and repeated cleanup."""
    configs = [
        {"omm": 0.27, "f_star10": -1.4, "hii_filter": "spherical-tophat", "recomb_model": "inhomogeneous"},
        {"omm": 0.34, "f_star10": -1.0, "hii_filter": "sharp-k", "recomb_model": "homogeneous"},
        {"omm": 0.31, "f_star10": -1.2, "hii_filter": "gaussian", "recomb_model": "none"},
    ]

    lib.p21_cuda_cleanup()
    for i, cfg in enumerate(configs):
        inputs = _make_small_inputs(seed=4200 + i, **cfg)
        lc_spec = RectilinearLightconer.between_redshifts(
            min_redshift=8.2,
            max_redshift=16.5,
            quantities=("brightness_temp", "neutral_fraction", "spin_temperature"),
            resolution=inputs.simulation_options.cell_size,
            cosmo=inputs.cosmo_params.cosmo,
        )
        with p21.config.use(USE_CUDA=False, direc=str(tmp_path / f"cpu_{i}")):
            cpu_lc = p21.run_lightcone(inputs=inputs, lightconer=lc_spec, regenerate=True, write=False)
        with p21.config.use(USE_CUDA=True, direc=str(tmp_path / f"gpu_{i}")):
            gpu_lc = p21.run_lightcone(inputs=inputs, lightconer=lc_spec, regenerate=True, write=False)

        for gkey in ("brightness_temp", "neutral_fraction", "spin_temperature"):
            np.testing.assert_allclose(
                gpu_lc.global_quantities[gkey],
                cpu_lc.global_quantities[gkey],
                rtol=5e-3,
                atol=5e-2,
                err_msg=f"cfg={i} {gkey}",
            )

    # Repeated cleanup + restart cycles
    for cycle in range(5):
        lib.p21_cuda_registry_clear()
        lib.p21_cuda_cleanup()
        lib.p21_cuda_cleanup()  # idempotent second cleanup
        inputs = _make_small_inputs(seed=4300 + cycle, use_ts_fluct=False, recomb_model="none")
        with p21.config.use(USE_CUDA=True, direc=str(tmp_path / f"cycle_{cycle}")):
            cv = p21.run_coeval(inputs=inputs, out_redshifts=[8.0], regenerate=True, write=False)[0]
            assert np.all(np.isfinite(cv.brightness_temp))


@requires_cuda_runtime
def test_cufft_plan_cache_eviction_and_layouts(tmp_path: Path) -> None:
    """Exercise >32 distinct cuFFT plan keys (cubic, non-cubic, odd dims) to verify LRU eviction."""
    lib.p21_cuda_cleanup()
    lib.p21_cuda_reset_stats()

    # Each (dim, hii_dim, ncf) generates multiple R2C/C2R plans across IC + PerturbField + IonBox
    shapes = [
        (16, 8, 1.0),
        (18, 9, 1.0),
        (20, 10, 1.0),
        (21, 7, 1.0),
        (22, 11, 1.0),
        (24, 12, 1.0),
        (24, 12, 1.5),
        (26, 13, 1.0),
        (28, 14, 1.0),
        (30, 15, 1.0),
        (32, 16, 1.0),
        (33, 11, 1.0),
        (34, 17, 1.0),
        (36, 12, 1.0),
        (36, 18, 1.0),
        (38, 19, 1.0),
        (40, 20, 1.0),
        (42, 14, 1.0),
    ]
    for idx, (dim, hii_dim, ncf) in enumerate(shapes):
        inputs = _make_small_inputs(
            seed=4400 + idx,
            dim=dim,
            hii_dim=hii_dim,
            ncf=ncf,
            use_ts_fluct=False,
            recomb_model="none",
        )
        with p21.config.use(USE_CUDA=True, direc=str(tmp_path / f"g_{idx}")):
            ic = p21.compute_initial_conditions(inputs=inputs, regenerate=True, write=False)
            pt = p21.perturb_field(redshift=9.0, inputs=inputs, initial_conditions=ic, regenerate=True, write=False)
            assert np.all(np.isfinite(pt.density))

    st = _get_stats()
    assert st.cufft_plan_misses > 32, f"Expected >32 plan misses, got {st.cufft_plan_misses}"
    assert st.cufft_plan_evictions > 0, "Expected cuFFT LRU evictions (>32 distinct plans)"

    # Re-run first shape after eviction and verify parity with CPU
    inp0 = _make_small_inputs(seed=4400, dim=16, hii_dim=8, ncf=1.0, use_ts_fluct=False, recomb_model="none")
    with p21.config.use(USE_CUDA=False, direc=str(tmp_path / "cpu0")):
        ic0 = p21.compute_initial_conditions(inputs=inp0, regenerate=True, write=False)
        cpu_pt0 = p21.perturb_field(redshift=9.0, inputs=inp0, initial_conditions=ic0, regenerate=True, write=False)
    with p21.config.use(USE_CUDA=True, direc=str(tmp_path / "gpu0")):
        gpu_pt0 = p21.perturb_field(redshift=9.0, inputs=inp0, initial_conditions=ic0, regenerate=True, write=False)
    np.testing.assert_allclose(gpu_pt0.density, cpu_pt0.density, rtol=5e-4, atol=5e-4)


@requires_cuda_runtime
def test_registry_budget_eviction_and_correctness(tmp_path: Path) -> None:
    """Force registry eviction under large allocations or repeated unique arrays and verify correctness."""
    # Allocate enough distinct host arrays or run multiple large-ish ICs if VRAM permits;
    # here we test explicit eviction correctness via many distinct PerturbedField outputs in memory.
    lib.p21_cuda_cleanup()
    lib.p21_cuda_reset_stats()
    inputs = _make_small_inputs(seed=4500, dim=64, hii_dim=32, use_ts_fluct=False, recomb_model="none")
    kept = []
    with p21.config.use(USE_CUDA=True, direc=str(tmp_path / "reg_evict")):
        ic = p21.compute_initial_conditions(inputs=inputs, regenerate=True, write=False)
        for z in np.linspace(15.0, 6.0, 12):
            kept.append(
                p21.perturb_field(redshift=float(z), inputs=inputs, initial_conditions=ic, regenerate=True, write=False)
            )
    with p21.config.use(USE_CUDA=False, direc=str(tmp_path / "reg_cpu")):
        cpu_pt = p21.perturb_field(redshift=15.0, inputs=inputs, initial_conditions=ic, regenerate=True, write=False)
    with p21.config.use(USE_CUDA=True, direc=str(tmp_path / "reg_gpu_recheck")):
        gpu_pt = p21.perturb_field(redshift=15.0, inputs=inputs, initial_conditions=ic, regenerate=True, write=False)
    np.testing.assert_allclose(gpu_pt.density, cpu_pt.density, rtol=5e-4, atol=5e-4)
    del kept
    gc.collect()


@requires_cuda_runtime
def test_low_vram_clean_fallback_and_no_crash(tmp_path: Path) -> None:
    """Consume almost all free VRAM temporarily and confirm clean error/fallback without segfault."""
    cudart = ctypes.CDLL("libcudart.so.12")
    cudart.cudaMemGetInfo.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    cudart.cudaFree.argtypes = [ctypes.c_void_p]

    lib.p21_cuda_cleanup()
    inputs = _make_small_inputs(seed=4600, dim=64, hii_dim=32, use_ts_fluct=False, recomb_model="none")
    # Initialize CUDA context first
    with p21.config.use(USE_CUDA=True, direc=str(tmp_path / "warmup")):
        _ = p21.compute_initial_conditions(inputs=inputs, regenerate=True, write=False)
    lib.p21_cuda_cleanup()

    free_b = ctypes.c_size_t()
    tot_b = ctypes.c_size_t()
    assert cudart.cudaMemGetInfo(ctypes.byref(free_b), ctypes.byref(tot_b)) == 0
    # Leave only ~16 MiB free so a 64^3 IC + cuFFT plans cannot fit on GPU
    hog_ptr = ctypes.c_void_p()
    hog_bytes = max(0, int(free_b.value) - 16 * 1024 * 1024)
    rc = cudart.cudaMalloc(ctypes.byref(hog_ptr), ctypes.c_size_t(hog_bytes))
    if rc != 0:
        pytest.skip(f"Could not allocate VRAM hog buffer of {hog_bytes} bytes (rc={rc})")

    try:
        with p21.config.use(USE_CUDA=True, direc=str(tmp_path / "low_vram")):
            ic = p21.compute_initial_conditions(inputs=inputs, regenerate=True, write=False)
            assert np.all(np.isfinite(ic.hires_density))
    finally:
        cudart.cudaFree(hog_ptr)
        # Clear sticky CUDA errors if any and verify subsequent GPU run recovers cleanly
        lib.p21_cuda_cleanup()

    with p21.config.use(USE_CUDA=True, direc=str(tmp_path / "recover")):
        lib.p21_cuda_reset_stats()
        ic_ok = p21.compute_initial_conditions(inputs=inputs, regenerate=True, write=False)
        assert np.all(np.isfinite(ic_ok.hires_density))
        assert _get_stats().ic_runs == 1


def _mp_worker(args: tuple[int, str]) -> dict[str, Any]:
    seed, cache_dir = args
    import py21cmfast as p21_w
    from py21cmfast.c_21cmfast import ffi as ffi_w, lib as lib_w

    inputs = p21_w.InputParameters(random_seed=seed).evolve_input_structs(
        DIM=24, HII_DIM=12, BOX_LEN=48.0, N_THREADS=1, USE_TS_FLUCT=False, RECOMB_MODEL="none"
    )
    with p21_w.config.use(USE_CUDA=True, direc=cache_dir):
        lib_w.p21_cuda_reset_stats()
        cv = p21_w.run_coeval(inputs=inputs, out_redshifts=[9.0], regenerate=True, write=False)[0]
        st = ffi_w.new("P21CudaStats *")
        lib_w.p21_cuda_get_stats(st)
        out = {
            "mean_tb": float(np.mean(cv.brightness_temp)),
            "ic_runs": int(st.ic_runs),
            "ion_runs": int(st.ionization_runs),
            "finite": bool(np.all(np.isfinite(cv.brightness_temp))),
        }
        lib_w.p21_cuda_cleanup()
        return out


@requires_cuda_runtime
def test_multiprocessing_spawn_workers(tmp_path: Path) -> None:
    """Verify multi-worker spawn initialization runs CUDA cleanly in each worker."""
    ctx = mp.get_context("spawn")
    jobs = [(4700 + i, str(tmp_path / f"w_{i}")) for i in range(4)]
    with ctx.Pool(processes=2) as pool:
        results = pool.map(_mp_worker, jobs)
    for r in results:
        assert r["finite"]
        assert r["ic_runs"] >= 1
        assert r["ion_runs"] >= 1


@requires_cuda_runtime
def test_fork_after_cuda_init_behavior(tmp_path: Path) -> None:
    """Audit behavior when fork() is called after parent initialized CUDA."""
    inputs = _make_small_inputs(seed=4800, dim=24, hii_dim=12, use_ts_fluct=False, recomb_model="none")
    with p21.config.use(USE_CUDA=True, direc=str(tmp_path / "parent")):
        _ = p21.compute_initial_conditions(inputs=inputs, regenerate=True, write=False)

    ctx = mp.get_context("fork")

    def _run_fork_child(tag: str) -> None:
        q: Any = ctx.Queue()

        def _forked_child() -> None:
            try:
                # Use N_THREADS=1 in the forked child to isolate CUDA post-fork fallback
                # from libgomp's own multi-threaded OpenMP fork() deadlock in prior CPU tests.
                child_inputs = inputs.evolve_input_structs(N_THREADS=1)
                with p21.config.use(USE_CUDA=True, direc=str(tmp_path / tag)):
                    ic_c = p21.compute_initial_conditions(
                        inputs=child_inputs, regenerate=True, write=False
                    )
                    q.put(("ok", bool(np.all(np.isfinite(ic_c.hires_density)))))
            except BaseException as exc:  # noqa: BLE001
                q.put(("exc", repr(exc)))

        proc = ctx.Process(target=_forked_child)
        proc.start()
        proc.join(timeout=30)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=5)
        assert proc.exitcode == 0, f"Forked child ({tag}) crashed/timed out with exitcode={proc.exitcode}"
        status, detail = q.get(timeout=5)
        assert status == "ok" and detail is True

    _run_fork_child("child")

    # Even if parent called p21_cuda_cleanup() before fork(), CUDA runtime still
    # forbids initializing CUDA in a forked child of the same process.
    lib.p21_cuda_cleanup()
    _run_fork_child("child_after_cleanup")
