# Upstream Draft PR Technical Addendum: Empirical Validation & Component Assessment

This addendum summarizes independent validation of the `cuda-native-v432` GPU modules on `21cmFAST v4.3.2` (`e4bd43b`) and evaluates component portability for upstream `21cmFAST` (`Meson + nanobind` architecture). Full reproducible logs, JSON telemetry, and pytest JUnit XMLs are stored under `reports/upstream-validation/`.

> **Build System Clarification**: We do **not** propose replacing upstream's Meson + nanobind build system with CFFI (`build_cffi.py`). All recommendations below assume porting self-contained C/CUDA subsystems (`cuda_api.h` boundary + `.cu` kernels) incrementally into upstream's `meson.build` targets while preserving Meson + nanobind. Direct benchmark comparison against ADACS PR #670 (`f303ad38`) on the test cluster (`phy-gpus`) was **BLOCKED** because `meson`, `ninja`, `cmake`, and `nanobind` were unavailable in that environment (`upstream_adacs_build.log`).

---

## 1. Resolution of Historical PR #670 Regressions

Tested on NVIDIA RTX A6000 48 GiB (`sm_86`, CUDA `12.6`, Threadripper PRO 5975WX) with `P21CudaStats` counters confirming full GPU dispatch (no silent CPU fallback on 3D boxes):

| Regression Scenario | Config | Lowres Density Corr | Global $T_{21}$ Max Abs Diff | Global $T_{21}$ Extrema Match | Voxel $T_{21}$ Rel RMS | $\Delta^2_{21}(k)$ Max Rel Diff |
| --- | --- | --- | --- | --- | --- | --- |
| `E-INTEGRAL` (3D Lightcone) | `96^3 / 32^3` | `0.999999999999976` | `0.00155 mK` | **Exact** (`maxima z=[21.27, 8.55]`, `minima z=[13.03, 6.02]`) | `1.68e-5` | `9.88e-5` |
| `CONST-ION-EFF` (3D Lightcone) | `96^3 / 32^3` | `0.999999999999976` | `0.00254 mK` | **Exact** (`maxima z=[23.05, 11.03]`, `minima z=[16.68, 7.19]`) | `2.55e-5` | `1.08e-4` |
| `E-INTEGRAL` `MINIMIZE_MEMORY` (`True` vs `False`) | `96^3 / 32^3` | — | `0.00000 mK` | **Exact** | `0.00` | — |
| `test_photoncons.py` (standalone & post-Phase-2) | 3 configs × 2 modes | — | — | **All 6 runs exited 0 (`32/32` CUDA on)** | — | — |

*(Note: `v4.3.2` `run_global_evolution` sets `HII_DIM=1`, which intentionally executes on CPU; both the ported `v4.2` `HII_DIM=1` test and full 3D GPU-dispatched tests passed.)*

---

## 2. Stateless `P21PhiloxRng` & 128-Seed `CHMF-SAMPLER` Statistical Validation

- **Bitwise Random123 Compliance**: `P21PhiloxRng` (`cuda_sampler.cu`) matched `Philox4x32-10` reference vectors **3/3 official KATs** and **1,000/1,000 random KATs** bitwise, remained bitwise identical across launch block sizes `32..1024`, preserved 8-bit `substream` (`0..255`) and `stream_id` across 56-bit counter carries/wraparound, and passed Uniform ($10^7$), Gaussian/tail ($a \in [0, 6]$), and Poisson ($\lambda \in [0, 10^6]$) distribution checks plus all 4 count/emit `SAMPLE_METHOD`s (`NUMBER-LIMITED`, `MASS-LIMITED`, `PARTITION`, `BINARY-SPLIT`).
- **128-Seed CHMF-SAMPLER Ensemble (`96^3 / 32^3`, `L=84 Mpc`, `seeds 81033..81160`)**:
  - Median compute time: `8.628s` (`cpu_gsl`) $\to$ `2.320s` (`cuda_default`, **3.72x**) $\to$ `1.813s` (`cuda_fast_philox`, **4.76x**, `2.47 GiB` peak VRAM).
  - Pre-registered ensemble tolerances ($N=128$, 10,000 bootstrap resamples):
    - Global $T_{21}$: `95% CI = [-0.058, +0.172] mK` (`|d|=0.081`); $x_{\mathrm{HI}}$: `[-0.00011, +0.00013]` (`|d|=0.006`); $T_s$: `[-0.12%, +0.12%]` (`|d|=0.005`); `sfrd_acg`: `[-0.52%, +0.22%]`; $n_{\mathrm{halo}}$ & $M_{\mathrm{tot}}/V$: max `|CI| <= 0.092%`; $\Delta^2_{21}(k \in [0.1, 1.0])$ median rel diff `0.411%` (max `2.242%`).
    - HMF bins ($\ge 20$ mean halos/box): all point-estimate mean differences $\le 1.88\%$ (sparse exponential-tail bins around `~27 halos/box` exhibit $\pm 5.8\text{–}6.8\%$ Monte Carlo Poisson CIs in both GSL and Philox comparisons).

---

## 3. Memory Safety, Sanitizer Verification & FMA Ablation

- **CUDA `compute-sanitizer` (CUDA 12.6)**: `0` errors across `memcheck --leak-check full` (`0 bytes leaked in 0 allocations`), `initcheck`, `synccheck`, and `racecheck` (`0 hazards`).
- **100-Iteration Alternating Soak**: `25,238` pool allocs == `25,238` frees (`post_cleanup_alloc_minus_free = 0`), `pool_used = pool_reserved = 0` after `p21_cuda_cleanup()`, `0.0 MiB` VRAM/RSS drift from iteration 50 to 100.
- **Two Safety Hardening Fixes Applied During Validation**:
  1. `cuda_runtime.cu`: PID tracking (`g_init_pid` / `g_fork_disabled`) so a process `fork()`ed after parent CUDA init safely falls back to CPU instead of hitting `cudaErrorInitializationError` / deadlock.
  2. `cuda_radiation.cu`: Content-hash validation (`p21_hash_host_bytes`) in `DeviceRadSetupCache` to prevent stale hits if `RadiationFieldsSetup` buffers are mutated in-place.
- **Host Fingerprint Scaling**: `p21_hash_host_bytes` runs at `23–36 GB/s` (`0.79 ms` at $192^3$ f32, `9.23 ms` at $384^3$ f32, `79.0 ms` at $768^3$ f32). Replacing full-buffer scans with dirty-bit tracking is recommended for $\ge 768^3$ grids.
- **FMA Ablation (`--fmad=false` vs `--fmad=true`)**: Enabling FMA changed `384^3` runtime by `0.4%` (`23.515s` vs `23.421s`), passed all `89` Phase 1–3 GPU tests, and preserved global $T_{21}$ extrema (`7.77e-5` vs `7.98e-5` voxel rel RMS).

---

## 4. Multi-Threaded CPU vs. CUDA Benchmarks (Single Cluster Node `a4`)

All timings measured with fair multi-threaded CPU baselines (`N_THREADS` tuned up to 32 on 32-core Threadripper PRO 5975WX vs. 1× RTX A6000 48 GiB):

| Simulation Suite | CUDA (median total) | Best CPU Baseline (median total) | Speedup vs Best CPU | Peak VRAM | Engineering Bottleneck / Observation |
| --- | --- | --- | --- | --- | --- |
| `E-INTEGRAL` `192^3/64^3` | `6.862s` (`t8`) | `17.363s` (`t16`; `t1=81.98s`) | **2.53x** | `0.86 GiB` | `t32` CPU regresses (`31.20s`) from OpenMP/memory contention |
| `E-INTEGRAL` `384^3/128^3` | `23.835s` (`t8`) | `66.524s` (`t16`; `t8=85.56s`) | **2.79x** | `3.19 GiB` | Lightcone-only speedup `3.52x` (`18.13s` vs `63.90s`) |
| `E-INTEGRAL` `768^3/256^3` (10-node LC) | `94.743s` (`t16`) | `590.890s` (`t32`) | **6.24x** | `21.13 GiB` | **Lightcone `10.98x`** (`52.57s` vs `577.41s`); **IC `0.30x`** (`41.71s` vs `12.52s`) due to host RNG + `3.5 GiB` H2D / `32.8 GiB` D2H |
| `L-INTEGRAL` `192^3/64^3` | `3.285s` (`t8`) | `6.373s` (`t16`) | **1.94x** | `0.74 GiB` | `hits=2,785`, `d2h=276 MiB` |
| `DEXM-ESF` `96^3/32^3` | `0.864s` (`t8`) | `2.778s` (`t8`) | **3.22x** | `0.35 GiB` | `d2h=9.1 MiB` |
| `CHMF-SAMPLER` `96^3/32^3` | `1.750s` (Philox) / `2.022s` (GSL) | `4.742s` (`t16`) | **2.71x** (Philox) | `1.38 GiB` | Philox avoids `174 MiB` H2D halo upload |
| `ACG/MCG` `192^3/64^3` (`CLASS+FLUCTS`) | `28.314s` (`cuda_t8`) | `20.346s` (`cpu_t16`; `cpu_t8=33.34s`) | `1.18x` (`t8`) / `0.72x` (`t16`) | `0.71 GiB` | Hybrid host/device workload (`909 MiB` D2H); should match host `N_THREADS=16` on `USE_CUDA=1` |

---

## 5. Proposed Staged Upstream Porting Sequence

Full component analysis (dependencies, overlap with `gpu-build-v4`/PR #670, numerical risks, GPU FP64 requirements, and minimal PR scopes) is detailed in `reports/upstream-validation/portability.md`:

1. **PR 1**: Shared CPU/GPU validation & anti-fallback test suite (`P21CudaStats` counters + PR #670 extrema parity) + standalone header-only `philox_rng.cuh` (`P21PhiloxRng`).
2. **PR 2**: Async CUDA memory pool (`cuda_mempool.cu`), fork-safe runtime lifecycle (`cuda_runtime.cu`), and cuFFT 32-entry LRU plan cache + GPU `filter_type == 5` (`2F3`) in `filtering.cu`.
3. **PR 3**: Batched multi-shell `RadiationFields` + FP64 `SpinTemperatureBox` ODE kernel + `EmissivityFields` (resolves PR #670 `E-INTEGRAL`/`CONST-ION-EFF` extrema regressions).
4. **PR 4**: Full `IonisationBox` excursion-set + 3D EDT + `MHR00` inhomogeneous recombinations (delivers the primary $768^3$ lightcone speedup while maintaining `test_photoncons.py` and `MINIMIZE_MEMORY`).
5. **PR 5**: Opt-in 4-method `CHMF-SAMPLER` GPU (`CUDA_FAST_HALO_SAMPLER`) + `DEXM-ESF` + `PerturbedHaloCatalog`.
