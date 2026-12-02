# Deep Source Comparison: Native CUDA v4.3.2 (`cuda-native-v432`) vs. Upstream ADACS GPU Port (`gpu-build-v4`, PR #622, PR #670)

**Snapshots audited**:
- **Local `cuda-native-v432`**: `4d0ac62c3b8b7ee04f84198b4e790d7f1b2afaba` (based on `v4.3.2` `e4bd43be6b87790e26f2b976b74b68c9a80e6222`)
- **Upstream `gpu-build-v4` branch**: `6e749b58771aff7b7d5046f1b3f1c773b1c25dd1` (commit date 2025-08-25)
- **Upstream PR #622 (`adacs-2024b` / InitialConditions GPU)**: stacked on `release-v4.2`
- **Upstream PR #670 (`adacs-gpu-optimisation`)**: `f303ad38834a30d050dfb2235dfb7f043f26ae46` (head closed 2026-06-13 when `v4.2` merged; stacked on PR #622)

---

## 1. Critical Divergence Between Upstream `gpu-build-v4` (`6e749b5`) and Historical PR #622 / #670 (`f303ad38`)

A direct tree and file inspection shows that **`gpu-build-v4` (`6e749b5`) does NOT match the code described in PR #622 and PR #670**:

1. **`gpu-build-v4` (`6e749b5`) is an earlier (Aug 2025) Meson/nanobind branch**:
   - Contains `meson.build`, `meson.options`, `src/py21cmfast/meson.build`, `src/py21cmfast/src/meson.build`.
   - **Missing** `InitialConditions_gpu.cu`, `InitialConditions_gpu.h`, `indexing.cuh`, and `tests/test_gpu_parity.py`.
   - `device_rng.cu` (83 lines) contains active debug `printf` statements (`"temp check rng init.\n"`, `"init device pointer = %p\n"`, `"updated device pointer = %p\n"`), allocates global `curandState *d_randStates` via `cudaMalloc` + `cudaMemcpyToSymbol`, and initializes `curand_init(random_seed, ind, 0, &d_randStates[ind])` (XORWOW stateful RNG).
   - `filtering.cu` (255 lines) implements device filter window functions (`filter_type` 0–4) without the cuFFT wrappers or `filter_type == 5` fallback described in PR #670.
   - `SpinTemperatureBox.cu` (260 lines) and `IonisationBox.cu` (240 lines) only contain partial helper kernels (`compute_and_reduce`, `compute_Fcoll`) rather than full stage drivers.
   - `Stochasticity.cu` (1031 lines) contains commented-out `WARNING: SAMPLE_METHOD ... not implemented for GPU, skipping` stubs for `NUMBER-LIMITED`, `PARTITION`, and `BINARY-SPLIT`, using `curandState` for `MASS-LIMITED` only.
2. **PR #670 (`f303ad38`, stacked on PR #622 / `release-v4.2`)** contains the substantially more complete ADACS GPU code described in those PRs:
   - Adds `InitialConditions_gpu.cu` (1,354 lines) with `subsample_box_packed_kernel` (source of PR #670's reported `lowres_density` correlation ~0.988 divergence vs CPU) and `copy_cufft_to_no_padding_kernel`.
   - Updates `MapMass_gpu.cu` (404 lines) with 2LPT support and static pointer cache (`static float *s_hires_density = NULL`) invalidated when `boxes->hires_density` pointer changes (no content hash).
   - Expands `filtering.cu` (616 lines) with `filter_box_gpu`, `filter_and_transform_gpu`, and `create_cufft_c2r_plan`, explicitly falling back to CPU `filter_box_cpu` for `filter_type == 5` (multiple-scattering `2F3`).
   - Expands `SpinTemperatureBox.cu` (1,032 lines) with `init_sfrd_gpu_data`, `launch_spin_temperature_kernel`, and `compute_spin_temperature_kernel` (note: PR #670 reports an extra local extremum in global $T_{21}$ on `E-INTEGRAL` and `CONST-ION-EFF`).
   - Still uses `USE_CUDA=TRUE` Meson build option (`-DUSE_CUDA=1` compile-time dispatch, `-arch=sm_60` fallback or `nvidia-smi` single-GPU auto-detect, `--extended-lambda --expt-relaxed-constexpr`), `cudaMalloc`/`cudaFree` per stage (no async memory pool or unified residency registry), and `device_rng.cu` (`curandState`, 78 lines).
3. **Upstream v4.3.2 (`e4bd43b`) architectural changes since v4.2 / PR #670**:
   - Commit `b9470850` (Aug 2026) removed `tests/test_minimize_memory.py` because `RadiationFields`/`EmissivityFields` refactoring removed `MINIMIZE_MEMORY` effects from `SpinTemperatureBox.c` (retained in `IonisationBox.c` for `kinetic_temperature`).
   - `v4.3.2` includes updated `RadiationFieldsSetup.c`, `EmissivityFields.c`, `Stochasticity.c` (`CHMF-SAMPLER` with 4 sampling methods and `USE_UPPER_STELLAR_TURNOVER`), and `IonisationBox.c` (`RECOMB_MODEL` inhomogeneous MHR spline + `IONISE_ENTIRE_SPHERE`).

---

## 2. File-by-File Architecture Audit of Local `cuda-native-v432` (`4d0ac62`)

| Component / File | Lines | Key Responsibilities & Findings |
| --- | --- | --- |
| `build_cffi.py` | 427 | CFFI build system; `USE_CUDA=0` compiles `cuda_stubs.c` with zero CUDA headers/libs. `USE_CUDA=1` compiles `src/py21cmfast/src/cuda/*.cu` with `nvcc -std=c++17 -rdc=true --fmad=false -O3`, emits `sm_70..sm_90` + PTX (`CUDA_ARCHS` override), performs `nvcc -dlink`, links `cudart cufft stdc++`, rejects `darwin`. Host C uses `-Ofast -fopenmp`. |
| `src/py21cmfast/src/cuda/cuda_api.h` | 210 | Clean `extern "C"` boundary between CFFI/C and `.cu` modules; runtime toggles (`p21_cuda_set_enabled`, `p21_cuda_set_fast_halo_sampler`), diagnostics (`P21CudaStats`), cache invalidation (`p21_cuda_invalidate_host_ptr`, `p21_cuda_registry_clear`, `p21_cuda_cleanup`), and stage entrypoints. |
| `src/py21cmfast/src/cuda/cuda_runtime.cu` | 154 | Lazy CUDA init (`p21_cuda_ensure_init`), single `cudaStreamNonBlocking` stream, `P21CudaStats` counters, `p21_cuda_cleanup()`. **Audit finding**: `g_initialized` is a static boolean without PID tracking (`getpid()`), so `fork()` *after* CUDA init in parent would inherit stale `g_initialized=true` (safe only if `spawn` or `fork` before init, as documented in `docs/cuda.rst`). |
| `src/py21cmfast/src/cuda/cuda_mempool.cu` | 359 | Async CUDA default memory pool (`cudaMemPoolAttrReleaseThreshold = UINT64_MAX`, trimmed on `p21_cuda_cleanup`). Content-hashed host-pointer residency registry (`p21_hash_host_bytes`, 4-lane 64-bit mixing over *every* byte of the host buffer; LRU eviction capped at `min(total_vram/2, 4 GiB)`). Prevents ABA pointer-reuse and in-place mutation staleness at the cost of a full host-buffer hash scan per lookup. |
| `src/py21cmfast/src/cuda/cuda_cufft.cu` | 366 | 32-entry LRU cuFFT plan cache keyed on `(nx, ny, nz, type, padded)`, supporting both unpadded `cufftPlan3d` and padded `cufftPlanMany` (matching FFTW padding). Implements all 6 k-space filter types (`FILTER_TOPHAT`, `SHARP_K`, `GAUSSIAN`, `EXP_MFP`, `SPHERICAL_SHELL_STRAIGHT_LINE`, and `SPHERICAL_SHELL_MULTIPLE_SCATTERING` `2F3` including `p21_gammainv` and `p21_asymptotic_2F3`). |
| `src/py21cmfast/src/cuda/cuda_rng.cu` | 786 | **Important distinction**: Implements exact bitwise-compatible GPU equivalents of the 5 GSL PRNGs used in `InitialConditions.c` (`mt19937`, `gfsr4`, `cmrg`, `mrg`, `taus2`) plus `gsl_rng_uniform_pos` / Box-Muller `gsl_ran_ugaussian` across OpenMP thread partitions (`N_THREADS`). **This is NOT Philox.** |
| `src/py21cmfast/src/cuda/cuda_ic.cu` | 821 | Full GPU `InitialConditions`: uses `cuda_rng.cu` when `hires_density` is zero, supports external `hires_density`, CLASS transfer splines, `V_CB_MODEL=FLUCTS`, `2LPT` gradients/Laplacian/FFT, and exact `p21_resample_coord` indexing (avoiding PR #670's `subsample_box_packed_kernel` divergence). |
| `src/py21cmfast/src/cuda/cuda_perturb.cu` | 410 | GPU `PerturbedField`: `LINEAR`, `ZELDOVICH`, `2LPT`, `PERTURB_ON_HIGH_RES`, `SMOOTH_EVOLVED_DENSITY_FIELD`, `KEEP_3D_VELOCITIES`; uses double-precision CIC/mass deposition accumulator (`d_resampled`) to avoid single-precision atomic loss, registers outputs in `DeviceFieldRegistry`. |
| `src/py21cmfast/src/cuda/cuda_sources.cu` | 1,648 | GPU Eulerian `EmissivityFields` (`emissivity_mturn_kernel`, `eulerian_emissivity_eval_kernel`, 9-way mean-fix reductions) and Lagrangian `EmissivityFields` (depositing `HaloCatalog` halos and/or sub-resolution UHMF integrals, supporting ACGs, MCGs, metallicity, upper turnover, photoheating feedback). |
| `src/py21cmfast/src/cuda/cuda_radiation.cu` | 1,682 | GPU `RadiationFieldsSetup` & `RadiationFields`: device-resident `elec_interp` tables, `fill_freqint_kernel`, `setup_xhii_interp_kernel`, batched `p21_cuda_compute_radiation_shells` R2C/C2R convolutions + shell accumulation. **Audit finding**: `g_setup_cache` (`acquire_rad_setup_cache`, lines 811–836) keys solely on pointer `rad_setup->m_xHII_low_box`, `num_pixels`, `num_R` without content hashing (`p21_hash_host_bytes`), unlike `DeviceFieldRegistry`! To be explicitly tested in Phase 4. |
| `src/py21cmfast/src/cuda/cuda_spin_temp.cu` | 733 | GPU `init_first_ts_kernel` and `compute_ts_fast_kernel` (double-precision ODE step for $x_e, T_K, T_S, J_{21,\mathrm{LW}}$, Ly$\alpha$ heating tables, CMB heating, Compton, X-ray heating, Wouthuysen-Field iteration). |
| `src/py21cmfast/src/cuda/cuda_ionization.cu` | 2,113 | Full GPU `IonisationBox`: `mcrit`, fully neutral fast-path, R2C preparation, multi-radius filtering + extrema reduction, conditional $N_{\mathrm{ion}}$ spline setup/eval, ionized region finding (`IONISE_ENTIRE_SPHERE` 3D EDT included), `MINIMIZE_MEMORY` support, ionized temperatures, and inhomogeneous MHR recombination table + pixel integration (`p21_cuda_ion_recomb_inhomo`). |
| `src/py21cmfast/src/cuda/cuda_brightness.cu` | 200 | GPU `BrightnessTemp` with optical depth $\tau_{21}$ self-absorption (`USE_TS_FLUCT`), double-precision mean reduction, and `InfinityorNaNError` check. |
| `src/py21cmfast/src/cuda/cuda_dexm.cu` | 804 | GPU `DEXM-ESF` excursion-set halo finder + 27-image periodic sphere painting + parallel compaction + overlap box downsampling. |
| `src/py21cmfast/src/cuda/cuda_halos.cu` | 253 | GPU `PerturbedHaloCatalog`: 1LPT/2LPT halo displacement + CIC turnover-mass lookup + stochastic halo property scaling relations. |
| `src/py21cmfast/src/cuda/cuda_sampler.cu` | 1,896 | GPU `dNdM` 1D & 2D inverse conditional HMF tables (32-point Gauss-Legendre per panel across 256 threads) + **`P21PhiloxRng`** (lines 358–502, stateless Philox4x32-10 PRNG with `c0` 32-bit counter, `c1[23:0]` counter carry, `c1[31:24]` 8-bit `substream`, `c2/c3` 64-bit `stream_id`, `k0/k1` 64-bit `seed`; uniform 53-bit double, Box-Muller `ugaussian`, Marsaglia-Devroye `ugaussian_tail`, Knuth + Hörmann PTRS `poisson`) + 2-pass count/scan/emit GPU halo grid and progenitor samplers (`NUMBER-LIMITED`, `MASS-LIMITED`, `PARTITION`, `BINARY-SPLIT`). |
| `src/py21cmfast/src/Stochasticity.c` | 1,387 | Dispatches `stochastic_halofield` to `p21_cuda_sample_halo_grids` / `p21_cuda_sample_halo_progenitors` only when both `USE_CUDA` and `CUDA_FAST_HALO_SAMPLER` are enabled and HMF interpolation is active (line 1136); note snapshot seed derivation `seed + (random_huge)(redshift * 1000)` at line 1129 is shared with CPU GSL path. |

---

## 3. Summary of Architectural Contrast

| Dimension | Upstream PR #670 (`f303ad38`, v4.2 base) | Local `cuda-native-v432` (`4d0ac62`, v4.3.2 base) |
| --- | --- | --- |
| Build system | Meson + nanobind (`USE_CUDA=TRUE`, single auto-detected `-arch`) | CFFI (`build_cffi.py`, `USE_CUDA=1`, multi-arch `sm_70..90` + PTX) |
| Runtime toggle | Compile-time `#if USE_CUDA` only | Compile-time + runtime `USE_CUDA` & `CUDA_FAST_HALO_SAMPLER` (`config`, env, CLI) |
| Memory management | Synchronous `cudaMalloc`/`cudaFree` per stage; static pointer cache in `MapMass_gpu.cu` | Async `cudaMallocFromPoolAsync` (`ReleaseThreshold=UINT64_MAX`) + content-hashed `DeviceFieldRegistry` |
| cuFFT management | Per-call `cufftPlan3d`/`cufftPlanMany` create & destroy (or manual handle) | 32-entry LRU plan cache (`cuda_cufft.cu`) |
| `filter_type == 5` (MS) | CPU fallback (`filter_box_cpu`) | Full GPU device evaluation (`p21_hyper_2F3` / `p21_asymptotic_2F3`) |
| Ionization & Recomb | Partial (`IonisationBox.cu` Fcoll helper only; IonBox main loop on CPU) | Complete GPU `IonisationBox` + inhomogeneous MHR recombinations + EDT |
| Radiation fields | Host-mediated / SpinTemp helper | Batched multi-shell cuFFT convolutions + device `elec_interp` |
| Halo / Lagrangian | Partial `Stochasticity.cu` (`MASS-LIMITED` only, stateful `curandState`) | Full `DEXM-ESF`, `PerturbedHaloCatalog`, `dNdM` tables, Lagrangian emissivity, & 4-method `CHMF-SAMPLER` with stateless `P21PhiloxRng` |
