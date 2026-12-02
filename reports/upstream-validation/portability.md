# Component Portability Assessment for Upstream ADACS Meson/nanobind Architecture

**Target upstream architecture**: `21cmfast/21cmFAST` `gpu-build-v4` (`6e749b5`) / PR #622 / PR #670 (`f303ad38`), which uses **Meson + nanobind** (`meson.build`, `src/py21cmfast/src/meson.build`) rather than CFFI (`build_cffi.py`).

> **Architectural Principle**: Do **NOT** replace upstream's Meson + nanobind build system with CFFI. Instead, port individual self-contained C/CUDA subsystems (`cuda_api.h` surface + `.cu` kernels) behind clean Meson build targets (`use_cuda` option) and nanobind bindings, adding runtime toggle/residency hooks (`p21_cuda_set_enabled`, `p21_cuda_cleanup`) where appropriate. Note that an empirical build attempt of PR #670 (`upstream_pr670_src`) on `phy-gpus` was **BLOCKED** by missing `meson`, `ninja`, `cmake`, and `nanobind` in the cluster environment ([upstream_adacs_build.log](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/benchmarks/upstream_adacs_build.log)), so upstream Meson integration estimates below are derived from source inspection of `gpu-build-v4` and PR #670.

---

## 1. Stateless Philox RNG (`P21PhiloxRng`)

- **Relevant files and functions**:
  - `cuda-native-v432`: `src/py21cmfast/src/cuda/cuda_sampler.cu` (`P21PhiloxRng` struct lines 358–502: `philox4x32_10`, `advance_counter`, `u01_open_double`, `u01_pos_double`, `ugaussian`, `ugaussian_tail`, `poisson_knuth`, `poisson_ptrs`, `poisson`).
  - Helper seed derivation shared with host: `src/py21cmfast/src/Stochasticity.c` lines 1129, 1161, 1165.
- **Dependencies**:
  - Zero external libraries beyond CUDA device intrinsics / `<stdint.h>` / `<math.h>`. Completely header-extractable into a standalone `.cuh` (`p21_philox.cuh`).
  - Note: Distinct from `src/py21cmfast/src/cuda/cuda_rng.cu`, which implements the 5 GSL IC PRNGs (`mt19937`, `gfsr4`, `cmrg`, `mrg`, `taus2`) for `InitialConditions`.
- **Overlap with upstream**:
  - Upstream uses `src/py21cmfast/src/device_rng.cu` (stateful `curandState` XORWOW array allocated via `cudaMalloc` and `cudaMemcpyToSymbol`). `P21PhiloxRng` completely eliminates per-thread `curandState` global memory allocation/state lifetime and makes count/emit passes launch-geometry-invariant.
- **Porting difficulty**: **Low** (can be extracted verbatim into a standalone header in PR #1).
- **Numerical risks**:
  - `substream` is masked `& 0xFFU` into `c1[31:24]` (`0..255` supported; `substream >= 256` wraps modulo 256).
  - Per-substream counter wraps at $2^{56}$ blocks (`c0` + `c1[23:0]`), leaving `c1[31:24]` and `c2/c3` untouched.
  - `ugaussian_tail(a)` returns `fabs(ugaussian())` (half-normal $\ge 0$) when `a <= 0` — physically safe for 21cmFAST (`nu_min >= 0`), but must be documented if reused elsewhere.
  - `Stochasticity.c` derives snapshot seeds via `seed + (unsigned long long)(redshift * 1000)` (shared with CPU GSL), creating collisions for `(seed, z)` vs `(seed + 1000, z - 1.0)`.
- **GPU architecture requirements**: Any NVIDIA SM supported by CUDA (`sm_60+`); pure 32-bit integer multiply-hi (`__umulhi`) + FP64 (`cos`/`sin`/`log`/`sqrt`).
- **Validation requirements**:
  - Random123 `Philox4x32-10` bitwise KAT suite (both official vectors and randomized `(ctr, key)` fuzz vectors).
  - Counter-carry across `0xFFFFFFFF` and $2^{56}$ wraparound preservation of `substream`/`stream_id`.
  - Uniform, Gaussian (including tail $\ge 6\sigma$), Poisson across $\lambda \in [0, 10^6]$ (Knuth $\lambda < 30$ vs Hörmann PTRS $\lambda \ge 30$).
- **Suggested minimal standalone PR scope**: Extract `P21PhiloxRng` into `src/py21cmfast/src/cuda/philox_rng.cuh` + C++/CUDA host-callable KAT unit test (zero changes to physics or build dependencies).

---

## 2. Halo Sampling Kernels (`CHMF-SAMPLER` GPU)

- **Relevant files and functions**:
  - `cuda-native-v432`: `src/py21cmfast/src/cuda/cuda_sampler.cu` (`p21_cuda_build_dndm_tables`, 2-pass count/scan/emit kernels for `sample_halo_grids` and `sample_halo_progenitors` across all 4 `SAMPLE_METHOD`s: `NUMBER-LIMITED`, `MASS-LIMITED`, `PARTITION`, `BINARY-SPLIT`), `cuda_halo_props.cuh`, `cuda_halos.cu` (`PerturbedHaloCatalog`), and dispatch hooks in `src/py21cmfast/src/Stochasticity.c` & `HaloCatalog.c`.
- **Dependencies**:
  - `P21PhiloxRng` (for launch-geometry-independent count/emit consistency), CUDA async pool / prefix-scan helper (currently uses custom block/warp reductions + Thrust/cub-free two-pass scan or device pool), `ScalingConstants`, `cosmology.h`, `hmf.h`, `interpolation.h`.
- **Overlap with upstream**:
  - `gpu-build-v4` `Stochasticity.cu` (1,031 lines) only supported `MASS-LIMITED` with stateful `curandState` and left stubbed warnings for `NUMBER-LIMITED`, `PARTITION`, and `BINARY-SPLIT`.
- **Porting difficulty**: **Medium–High** (requires careful struct/constant synchronization with upstream v4.3+ `Stochasticity.c` and explicit opt-in toggle `CUDA_FAST_HALO_SAMPLER`).
- **Numerical risks**:
  - Replaces CPU GSL PRNG stream with independent `P21PhiloxRng` stream: **single-seed voxel parity does NOT apply**; validation must test statistical ensemble equivalence.
  - Shared snapshot seed collision inherited from `Stochasticity.c:1129`.
  - Requires matching host allocation factor (`HALO_CATALOG_MEM_FACTOR`) or dynamic overflow check.
- **GPU architecture requirements**: `sm_70+` recommended (`cudaMallocFromPoolAsync` / warp intrinsics; `sm_60` workable if synchronous allocator fallback is kept).
- **Validation requirements**:
  - Reproducibility & launch-geometry independence across block sizes for all 4 `SAMPLE_METHOD`s.
  - Multi-seed ensemble validation ($N \ge 64$–$128$ seeds) on HMF, $n_{\mathrm{halo}}$, $M_{\mathrm{tot}}/V$, SFRD, global $T_{21}/x_{\mathrm{HI}}/T_s$, and $\Delta^2_{21}(k)$, plus deterministic GSL parity (`CUDA_FAST_HALO_SAMPLER=False`).
- **Suggested minimal standalone PR scope**: Port `dNdM` table builder + 2-pass count/scan/emit `CHMF-SAMPLER` behind an explicit `CUDA_FAST_HALO_SAMPLER` opt-in flag after `philox_rng.cuh` lands.

---

## 3. cuFFT LRU Plan Cache & k-Space Filtering

- **Relevant files and functions**:
  - `cuda-native-v432`: `src/py21cmfast/src/cuda/cuda_cufft.cu` (`p21_cuda_fft_r2c`, `p21_cuda_fft_c2r`, `p21_cuda_fft_clear_cache`, `p21_cuda_copy_and_filter_box`, `p21_cuda_filter_box`, 32-entry LRU plan cache, device `2F3` multiple-scattering kernel via `p21_gammainv` and `p21_asymptotic_2F3`), plus `cuda_common.cuh` (`p21_get_ms_filter_params` host bridge from `filtering.c`).
- **Dependencies**:
  - `libcufft`, `p21_cuda_pool_alloc`/`free` (or raw `cudaMalloc`), `cuda_common.cuh`. Completely decoupled from halo/radiation physics.
- **Overlap with upstream**:
  - Replaces per-call `cufftPlan3d`/`cufftPlanMany` create & destroy in PR #670 `filtering.cu` (616 lines) and eliminates the CPU fallback for `filter_type == 5` (`SPHERICAL_SHELL_MULTIPLE_SCATTERING`).
- **Porting difficulty**: **Low**.
- **Numerical risks**:
  - Must maintain mutex locking around plan cache & `cufftSetStream`.
  - Plan eviction (>32 distinct `(nx, ny, nz, type, padded)` tuples) must drain the bound stream or synchronize safely before `cufftDestroy`.
  - Multiple-scattering `filter_type == 5` (`2F3`) must match CPU `filtering.c` precision across asymptotic regimes.
- **GPU architecture requirements**: Any NVIDIA SM supported by cuFFT (`sm_60+`). Depends on linking `cufft` in `src/py21cmfast/src/meson.build` (already linked by PR #670).
- **Validation requirements**:
  - Parity against CPU FFTW for all 6 filter types (`0..5`), cubic and `NON_CUBIC_FACTOR != 1.0`, odd/even dimensions, padded vs unpadded R2C/C2R layouts.
  - Cache eviction stress test (>32 distinct plan keys) verifying `cufft_plan_evictions > 0`, zero errors under `compute-sanitizer memcheck`, and zero leaks on `p21_cuda_fft_clear_cache()`.
- **Suggested minimal standalone PR scope**: Drop-in replacement/upgrade of PR #670 `filtering.cu` adding the 32-entry LRU plan cache and `filter_type == 5` GPU kernel.

---

## 4. Async CUDA Memory Pool

- **Relevant files and functions**:
  - `cuda-native-v432`: `src/py21cmfast/src/cuda/cuda_mempool.cu` (`p21_cuda_pool_init`, `p21_cuda_pool_alloc`, `p21_cuda_pool_free`, `p21_cuda_pool_trim`), `src/py21cmfast/src/cuda/cuda_runtime.cu` (`p21_cuda_ensure_init`, `p21_cuda_cleanup`, `g_init_pid`/`g_fork_disabled`).
- **Dependencies**:
  - CUDA Runtime >= 11.2 for `cudaMallocFromPoolAsync` / `cudaMemPoolAttrReleaseThreshold` (graceful compile-time/runtime fallback to `cudaMallocAsync` / `cudaMalloc` exists via `#if CUDART_VERSION >= 11020` and `cudaDevAttrMemoryPoolsSupported` check).
- **Overlap with upstream**:
  - Upstream PR #670 uses synchronous `cudaMalloc`/`cudaFree` per stage (causing allocation overhead and stream stalls).
- **Porting difficulty**: **Low**.
- **Numerical risks**:
  - None directly (pure allocation layer), **except** driver/process lifecycle: `cudaMemPoolAttrReleaseThreshold = UINT64_MAX` retains freed pool backing memory until `p21_cuda_cleanup()`, so callers monitoring VRAM via `cudaMemGetInfo` must distinguish pool-retained memory from leaks.
  - `fork()` after CUDA init must detect PID mismatch (`g_init_pid != getpid()`) and disable CUDA cleanly in child processes (bug found & fixed during this validation).
- **GPU architecture requirements**: Any SM supported by CUDA 11.2+ driver with WDDM/TCC/Linux stream-ordered allocator support (automatic runtime fallback where `cudaDevAttrMemoryPoolsSupported == 0`).
- **Validation requirements**:
  - 100-iteration mixed-workload soak checking `alloc_calls == free_calls` and `pool_reserved_current == pool_used_current == 0` after `p21_cuda_cleanup()`.
  - `compute-sanitizer --tool memcheck --leak-check full` (`0 bytes leaked`).
  - Multi-process `spawn` and post-init `fork()` safety tests.
- **Suggested minimal standalone PR scope**: Small self-contained `cuda_mempool.cu` + `cuda_runtime.cu` module wired into Meson `dependency('cuda', modules: ['cudart'])` and exposed cleanup hook.

---

## 5. Content-Fingerprint Residency Registry (`DeviceFieldRegistry`)

- **Relevant files and functions**:
  - `cuda-native-v432`: `src/py21cmfast/src/cuda/cuda_mempool.cu` (`p21_hash_host_bytes`, `p21_cuda_registry_get_or_upload`, `p21_cuda_registry_put_copy`, `p21_cuda_registry_put_owned`, `p21_cuda_invalidate_host_ptr`, `p21_cuda_registry_clear`), `src/py21cmfast/src/cuda/cuda_radiation.cu` (`rad_setup_entry_matches` fixed during this validation).
- **Dependencies**:
  - Async pool (`p21_cuda_pool_alloc`/`free`), CUDA stream, host read access to struct arrays.
- **Overlap with upstream**:
  - Upstream `MapMass_gpu.cu` uses an ad-hoc `static float *s_hires_density = NULL` pointer cache with no content hashing (vulnerable to ABA pointer reuse and in-place Python array edits).
- **Porting difficulty**: **Low–Medium** (easy as C/CUDA helper; careful integration needed if upstream nanobind objects copy/move host buffers or mutate them outside C entrypoints).
- **Numerical risks**:
  - Stale-cache / ABA silent scientific corruption if ANY secondary cache (`g_setup_cache`, `g_accum_cache`, `g_d_mhr_*`) keys by raw pointer without hashing — **verified and fixed** for `DeviceRadSetupCache` in `cuda_radiation.cu`. Note `g_accum_cache` and MHR tables remain pointer/param-keyed for accumulation within one redshift step, and callers mutating arrays manually should avoid stale assumptions.
  - CPU overhead of full-buffer hashing grows linearly with grid size: measured `0.79 ms` at $192^3$ float32, `9.23 ms` at $384^3$ float32, `79.0 ms` at $768^3$ float32, and `158.2 ms` at $768^3$ float64 ([fingerprint_overhead.json](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/memory/fingerprint_overhead.json)). At $768^3$, repeated full-buffer scans should be replaced or skipped when dirty-tracking/nanobind ownership flags are available.
- **GPU architecture requirements**: Hardware-agnostic; LRU budget caps at `min(total_vram / 2, 4 GiB)` (`p21_cuda_total_mem_bytes`).
- **Validation requirements**:
  - Explicit in-place host buffer mutation tests (NumPy slice write without pointer change).
  - ABA virtual-address reuse tests.
  - Registry LRU budget eviction stress tests and repeated `registry_clear()`/`cleanup()` cycles.
- **Suggested minimal standalone PR scope**: Pair with async memory pool (`cuda_mempool.cu`) or introduce as shared `DeviceFieldRegistry` helper replacing `MapMass_gpu.cu`'s static pointer cache (consider dirty-bit fast-path in future for $\ge 768^3$).

---

## 6. Ionization Kernels (`IonisationBox`)

- **Relevant files and functions**:
  - `cuda-native-v432`: `src/py21cmfast/src/cuda/cuda_ionization.cu` (2,113 lines: `P21CudaIonCtx`, `p21_cuda_ion_begin`, multi-radius k-space filtering + excursion-set extrema reduction, conditional $N_{\mathrm{ion}}$ spline, `IONISE_ENTIRE_SPHERE` 3D Euclidean Distance Transform, `MINIMIZE_MEMORY` handling, ionized box temperature update, `p21_cuda_ion_finish`) + `src/py21cmfast/src/IonisationBox.c`.
- **Dependencies**:
  - `cuda_cufft.cu` (plan cache + all 6 filters), `cuda_mempool.cu` (async pool + registry), inhomogeneous recombinations (`cuda_ionization.cu` MHR helpers), `bubble_helper_progs` / `recombinations.h`.
- **Overlap with upstream**:
  - Upstream PR #670 `IonisationBox.cu` (240 lines) only accelerated `compute_Fcoll` helpers; the full excursion-set radius loop, EDT, temperature, and recombination integration stayed on CPU. This component provides the single largest lightcone speedup (`11.0x` lightcone speedup at $768^3/256^3$ alongside `SpinTemperatureBox` + `RadiationFields`).
- **Porting difficulty**: **Medium–High** (2,113 lines tightly coupled to `IonisationBox.c` v4.3.2 control flow and struct layout).
- **Numerical risks**:
  - `MINIMIZE_MEMORY=True` vs `False` consistency (verified `0.0 mK` / `0.0` voxel diff here, historical failure in PR #670).
  - `CONST-ION-EFF` & `E-INTEGRAL` global $T_{21}$ extrema preservation (verified exact index/redshift match here; historical PR #670 discrepancy).
  - Double-precision vs single-precision global mean reductions (`z_photoncons` / `alpha-photoncons` sensitivity — verified exact pass across all 6 isolated & post-Phase-2 `test_photoncons.py` runs).
- **GPU architecture requirements**: Moderate shared memory & atomic operations; VRAM scales with `HII_DIM^3` work buffers (verified within 21.6 GiB peak VRAM at $768^3/256^3$, fits comfortably in 24–48 GiB GPUs).
- **Validation requirements**:
  - Full `test_global_evolution.py`, `test_photoncons.py` (standalone & after multi-stage GPU runs), `E-INTEGRAL` & `CONST-ION-EFF` 3D extrema parity, `MINIMIZE_MEMORY` parity, `IONISE_ENTIRE_SPHERE` & all `HII_FILTER` modes.
- **Suggested minimal standalone PR scope**: Port after cuFFT cache (`filtering.cu`) and `cuda_mempool.cu` are merged; split `IonisationBox` main radius loop + EDT first, leaving inhomogeneous recombinations cleanly modularized.

---

## 7. Inhomogeneous Recombinations (`MHR00` Spline & Integration)

- **Relevant files and functions**:
  - `cuda-native-v432`: `src/py21cmfast/src/cuda/cuda_ionization.cu` (`g_d_mhr_y`, `g_d_mhr_c` GSL spline upload, `p21_cuda_ion_recomb_inhomo`), `src/py21cmfast/src/recombinations.c` / `IonisationBox.c`.
- **Dependencies**:
  - `IonisationBox` device context, GSL `MHR00` interpolation spline coefficients precomputed on host (`gsl_spline`).
- **Overlap with upstream**:
  - Minimal/None in `gpu-build-v4` / PR #670 (CPU-only in upstream).
- **Porting difficulty**: **Low–Medium** (clean self-contained kernel consuming uploaded spline arrays and cumulative recombination grids).
- **Numerical risks**:
  - GSL spline coefficient table `g_d_mhr_*` stays persistent between calls and must be freed cleanly on `p21_cuda_ionization_cleanup()` (verified 0 leaks under `compute-sanitizer memcheck` & 100-iter soak).
  - Requires keeping device spline lookup bit-consistent with CPU `splint` clamping at domain bounds.
- **GPU architecture requirements**: Any SM (`sm_60+`); negligible extra VRAM.
- **Validation requirements**:
  - Parity of `cumulative_recombinations`, `neutral_fraction`, and `brightness_temp` against CPU across `RECOMB_MODEL` (`"inhomogeneous"`, `"homogeneous"`, `"none"`) and `CELL_RECOMB=True/False`.
- **Suggested minimal standalone PR scope**: Small follow-up PR on top of GPU `IonisationBox` (or sub-module within it).

---

## 8. Batched Radiation-Field Calculations (`RadiationFieldsSetup` & `RadiationFields`)

- **Relevant files and functions**:
  - `cuda-native-v432`: `src/py21cmfast/src/cuda/cuda_radiation.cu` (1,682 lines: `p21_cuda_fill_freqint_tables`, `p21_cuda_compute_radiation_fields_setup`, `p21_cuda_compute_radiation_shells`, `p21_cuda_radiation_clear`, `DeviceRadSetupCache`, `DeviceRadAccumCache`, `DeviceElecInterpCache`), `src/py21cmfast/src/RadiationFieldsSetup.c`, `RadiationFields.c`, and `_compute_radiation_fields_cuda` in `src/py21cmfast/drivers/single_field.py`.
  - **Paired SpinTemp kernel**: `src/py21cmfast/src/cuda/cuda_spin_temp.cu` (733 lines: `p21_cuda_compute_ts_box`, `compute_ts_fast_kernel` ODE integration).
- **Dependencies**:
  - `cuda_cufft.cu`, `cuda_mempool.cu`, `p21_hash_host_bytes` (for `DeviceRadSetupCache` content validation), `elec_interp` tables.
- **Overlap with upstream**:
  - PR #670 `SpinTemperatureBox.cu` (1,032 lines) GPU-accelerated `SpinTemperatureBox` kernels, **where PR #670 reported extra local extrema regressions** on `E-INTEGRAL` & `CONST-ION-EFF` and still performed high host-device round-trips. `cuda_radiation.cu` batches all `N_STEP_TS` cuFFT shell convolutions in GPU device memory without host staging per shell.
- **Porting difficulty**: **Medium–High** (`RadiationFieldsSetup` + `RadiationFields` in v4.3.2 use `float64` output arrays — see upstream `#744` TODO in `outputs.py:1829` — and batching required a thin Python driver hook `_compute_radiation_fields_cuda`).
- **Numerical risks**:
  - **High sensitivity to stale `DeviceRadSetupCache`**: must hash *all* setup arrays (`m_xHII_low_box`, `inverse_val_box`, `inverse_diff`, `freq_int_*_tbl`, `freq_int_*_tbl_diff`), fixed during this audit.
  - Note `RadiationFields` uses `double` (`float64`) arrays (high H2D/D2H bandwidth on `e_integral_768`: `34.4 GB` total D2H across 19 steps and on `mcg192`!).
  - `SpinTemperatureBox` ODE solver uses double precision in `cuda_spin_temp.cu` and shows `<= 0.085 K` max abs $T_s$ difference and exact global $T_{21}$ extrema match against CPU (`fma_ablation.json`, `pr670_regressions.json`).
- **GPU architecture requirements**: **Important**: Requires native FP64 (`double`) arithmetic support (`compute_ts_fast_kernel` and `RadiationFields` buffers); runs fast on workstation/datacenter GPUs (RTX A6000 / L40S / H200 / A100), while consumer GPUs with 1:64 FP64 throughput will spend more time in FP64 shell accumulations unless upstream #744 switches `RadiationFields` to FP32.
- **Validation requirements**:
  - `E-INTEGRAL`, `CONST-ION-EFF`, `L-INTEGRAL`, `CHMF-SAMPLER`, and `USE_MCGS=True` lightcone parity (`Ts`, `x_e`, `J_21_LW`, global $T_{21}$ extrema).
  - Stale `RadiationFieldsSetup` reuse and in-place array mutation test (`test_rad_setup_reuse_after_cpu_mutation`).
- **Suggested minimal standalone PR scope**: Split into (a) `cuda_radiation` batched shells + `fill_freqint_tables` PR and (b) `cuda_spin_temp` FP64 ODE kernel PR.

---

## 9. Lagrangian Emissivity, Perturbed Halo Catalog, & Mini-Halos (`ACG/MCG`)

- **Relevant files and functions**:
  - `cuda-native-v432`: `src/py21cmfast/src/cuda/cuda_sources.cu` (`p21_cuda_build_mturn_grids`, `p21_cuda_emissivity_begin`, `eulerian_emissivity_eval_kernel`, Lagrangian halo deposition + sub-resolution UHMF integral), `cuda_halos.cu` (`p21_cuda_perturb_halo_catalog`), `cuda_dexm.cu` (`p21_cuda_find_dexm_halos`).
- **Dependencies**:
  - `cuda_cufft.cu`, `cuda_mempool.cu`, `scaling_relations.h`, `cosmology.h`, `hmf.h`.
- **Overlap with upstream**:
  - Partial halo/emissivity fragments existed in `gpu-build-v4`; `DEXM-ESF` & full `USE_MCGS`/`USE_UPPER_STELLAR_TURNOVER`/`USE_METALLICITY`/`LymanWerner` mini-halo turnovers + Lagrangian emissivity grids are new in `cuda-native-v432`.
- **Porting difficulty**: **Medium** (`cuda_sources.cu` and `cuda_halos.cu` sit cleanly behind `EmissivityFields.c` and `PerturbedHaloCatalog.c` C interfaces).
- **Numerical risks**:
  - Atomic FP32/FP64 accumulation order in CIC/halo grid deposition introduces small `~1e-5` deterministic differences vs OpenMP CPU loop order.
  - Benchmark caveat: On `mcg_minihalos_192` (`POWER_SPECTRUM='CLASS'`, `V_CB_MODEL='FLUCTS'`, `USE_MCGS=True`), `cuda_t8` (`28.31s`) beat `cpu_t8` (`33.34s`, `1.18x`) but trailed optimal `cpu_t16` (`20.35s`), because remaining host-side `CLASS` / `RadiationFieldsSetup` / lightcone steps run on fewer CPU threads (`8` vs `16`) and transfer `~953 MB` D2H (`native_cuda_benchmarks.json`).
- **GPU architecture requirements**: `sm_70+` (`atomicAdd` on `double` natively supported in hardware on `sm_60+`).
- **Validation requirements**:
  - `test_cuda_phase2.py` (`L-INTEGRAL`, `mcgs_fb_ts`) and `test_cuda_phase3.py` (`DEXM-ESF`, `PerturbedHaloCatalog` parity).
  - Multi-thread CPU fair baseline comparison (`cpu_t16` vs `cuda_t16`) for `USE_MCGS=True` runs.
- **Suggested minimal standalone PR scope**: Port Eulerian/Lagrangian `cuda_sources.cu` first (high speedup on standard `E-INTEGRAL`/`L-INTEGRAL`/`CHMF-SAMPLER`), then follow with `cuda_halos.cu` and `cuda_dexm.cu` (`DEXM-ESF`).

---

## 10. CPU/GPU Validation Infrastructure

- **Relevant files and functions**:
  - Existing suite: `tests/test_cuda_phase1.py` (IC, PerturbedField), `tests/test_cuda_phase2.py` (Emissivity, Radiation, SpinTemp, IonBox, BrightnessTemp, Lightcone), `tests/test_cuda_phase3.py` (`dNdM`, `PerturbedHaloCatalog`, `DEXM-ESF`, `CHMF-SAMPLER`, `L-INTEGRAL`).
  - Newly added upstream-validation suite:
    - `tests/test_cuda_upstream_regressions.py` & `devel/run_pr670_regressions.py` (PR #670 parity & `v4.2`-ported `MINIMIZE_MEMORY` diagnostics).
    - `tests/test_cuda_philox_rng.py`, `devel/validate_philox_rng.cu`, `devel/run_philox_validation.py` (Random123 KATs, carries, distributions).
    - `tests/test_cuda_memory_residency.py`, `devel/validate_memory_soak.py`, `devel/run_sanitizer_target.py`, `devel/bench_fingerprint_overhead.py` (ABA, in-place mutation, `spawn`/`fork`, cuFFT/registry eviction, 100-iter soak, sanitizer target).
    - `devel/run_chmf_ensemble_validation.py` & `reports/upstream-validation/ensemble/protocol.md` (multi-seed statistical ensemble framework).
    - `devel/run_upstream_benchmarks.py` & `devel/run_fma_ablation.py` (multi-thread fair CPU benchmarks + FMA ablation).
- **Dependencies**:
  - `pytest`, `numpy`, `scipy`, `powerbox`; `nvcc` only for `validate_philox_rng.cu` standalone harness; `compute-sanitizer` optional for CI GPU sanitizer lane.
- **Overlap with upstream**:
  - Upstream PR #670 added `tests/test_gpu_parity.py` (~200 lines) and saw `test_global_evolution.py` / `test_minimize_memory.py` failures in CI. `cuda-native-v432`'s validation suite cleanly separates deterministic parity from stochastic ensemble statistics and explicitly verifies GPU kernel call counters (`P21CudaStats`).
- **Porting difficulty**: **Very Low** (pure Python/pytest + optional standalone `.cu` microbenchmark; adapts directly to Meson/nanobind build outputs via a tiny helper mapping runtime toggle / kernel counters).
- **Numerical risks**:
  - Requires keeping `P21CudaStats` counters (or equivalent kernel-call counters) exposed to Python so tests **cannot** silently pass via CPU fallback.
- **GPU architecture requirements**: Runs on any GPU node; CPU-only CI runners cleanly skip GPU-only tests when `is_compiled == 0` / `USE_CUDA=0`.
- **Validation requirements**: Run CPU-only build, GPU-enabled build, and GPU-disabled runtime modes on CI PRs (`phase1/2/3` + `upstream_regressions` + `philox` KAT).
- **Suggested minimal standalone PR scope**: **High-value first PR** alongside or right ahead of kernel PRs — gives upstream ADACS/maintainers regression gates (`P21CudaStats` non-fallback assertions, PR #670 extrema parity, Philox KATs, ABA/residency checks) even before individual kernels are ported.

---

## Recommended Staged Upstream Integration Roadmap (Keep Meson + nanobind)

1. **PR 1 — Validation Harness + Stateless `philox_rng.cuh`**: Zero architectural disruption; establishes Philox4x32-10 KATs, `P21CudaStats` anti-fallback assertions, and PR #670 extrema/minimize-memory regression gates.
2. **PR 2 — Async Mempool (`cuda_mempool.cu`) + Runtime Fork/Cleanup Guards + cuFFT LRU Cache & `2F3` Filter (`cuda_cufft.cu`)**: Low risk, eliminates `cudaMalloc`/`cufftPlan` churn across upstream stages, and closes the `filter_type == 5` CPU fallback.
3. **PR 3 — `RadiationFields` Batched Shells + `SpinTemperatureBox` + `EmissivityFields`**: Resolves PR #670's historical `E-INTEGRAL`/`CONST-ION-EFF` global $T_{21}$ extrema divergence with content-hashed `DeviceRadSetupCache`.
4. **PR 4 — Full `IonisationBox` + MHR00 Inhomogeneous Recombinations**: Delivers the main lightcone speedup (`6.24x` end-to-end / `11.0x` lightcone at $768^3/256^3$) while preserving `test_photoncons.py` & `MINIMIZE_MEMORY`.
5. **PR 5 — Opt-in `CHMF-SAMPLER` GPU (`CUDA_FAST_HALO_SAMPLER`) + `DEXM-ESF` + `PerturbedHaloCatalog`**: Adds 4-method GPU stochastic halo sampling (`4.76x` ensemble speedup at $96^3$) verified against 128-seed statistical equivalence tolerances.
