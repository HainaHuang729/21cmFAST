# Upstream Draft PR Technical Addendum: Empirical Validation & Component Assessment

This addendum summarizes independent validation of the `cuda-native-v432` GPU modules on `21cmFAST v4.3.2` (`e4bd43b`) and evaluates component portability for upstream `21cmFAST` (`Meson + nanobind` architecture). Full reproducible logs, JSON telemetry, and pytest JUnit XMLs live under `reports/upstream-validation/` on branch `validation/upstream-v432` (code+tests verified at `9eea7732`; Stage-2 `N = 512` ensemble run at `8573a1ff` with identical C/CUDA sources; large-box/FMA probes retained from `4bc40215`).

> **Build System Clarification & Blockers**: We do **not** propose replacing upstream's Meson + nanobind build system with CFFI (`build_cffi.py`). All recommendations assume incremental extraction of C/CUDA subsystems behind `cuda_api.h` into `meson.build` targets. Direct execution comparison against ADACS PR #670 (`f303ad38`) on `phy-gpus` remains **BLOCKED** (`upstream_adacs_build_final.log`: `meson`, `ninja`, `cmake`, `nanobind` unavailable).

---

## 1. Functional Regressions, P0 Matrix & GPU Dispatch Verification (`9eea7732`)

Tested on RTX A6000 (`sm_86`, CUDA `12.6`, Threadripper PRO 5975WX) across the 8-file P0 matrix (`--fmad=false`):
- `build_cpu` (`USE_CUDA=0`, zero CUDA linkage in `ldd_cpu_final.txt`): **`23 passed, 100 skipped, 1 xfailed`** (`final_cpu_only.log`).
- `build_cuda` (`P21_USE_CUDA=0`): **`123 passed, 1 xfailed`** (`final_cuda_disabled.log`).
- `build_cuda` (`P21_USE_CUDA=1`): **`123 passed, 1 xfailed`** (`final_cuda_enabled.log`).
- **PR #670 Regressions**: Enforces strict `rtol=0.0, atol=0.1` (`0.1 mK`) on `brightness_temp` and `valid k-bins > 0` + CPU/GPU `bin_avg` alignment (`rtol=1e-12`). `P21CudaStats` telemetry (`gpu_dispatch_audit_final.json`) confirms `0` GPU calls when disabled and full GPU kernel execution across `E-INTEGRAL` (`radiation_update_runs=875`), `CHMF-SAMPLER` (`halo_sampler_runs=3`), and `DEXM-ESF` (`halo_dexm_runs=3`). Detailed `96^3/32^3` comparison (`pr670_regressions.json`, `4d0ac62`): `lowres_density_corr = 0.9999999999999761`, exact global $T_{21}$ extrema, voxel $T_{21}$ rel RMS `<= 2.55e-5`, and `MINIMIZE_MEMORY` delta `= 0.0 mK`.

---

## 2. `P21PhiloxRng` Validation (`9eea7732`) & Expanded `CHMF-SAMPLER` Ensemble (`N = 128` / `512`)

- **Direct `P21PhiloxRng` Verification**: `extract_p21_philox_struct()` extracts the verbatim `struct P21PhiloxRng` from `cuda_sampler.cu` (`SHA256: edd5905dfc5e0044c860f522598c625fc58bb8ff74dfdf810c4054b4623b3963` in `philox_validation_final.json`, `overall_status: PASS`). Explicitly documents 56-bit block counter (`2^56` blocks per substream), 8-bit `substream` (`0..255`), and 64-bit `stream_id`, with `static_assert` restricting production callers to substreams `{0, 1}`. Regular `pytest` runs KATs, carries, geometry invariance, distribution smoke tests, and 4-method count/emit smoke tests.
- **Stage-2 `N = 512` CHMF-SAMPLER Ensemble (`8573a1ff`, `seeds = 81033..81544`, unchanged `±3.0%` HMF tolerance, ratio-of-means paired bootstrap + 5-node redshift-resolved globals)**:
  - **Runtime ($96^3/32^3$, `L=84 Mpc`)**: `cpu_gsl` `7.352s` $\to$ `cuda_default` `2.231s` (**`3.29x`**) $\to$ `cuda_fast_philox` `1.786s` (**`4.12x`**, `1.412 GiB` peak VRAM).
  - **`cuda_default_vs_cpu_gsl`**: **`PASS`** — `18/18` HMF bins pass `±3.0%` 95% CI, plus all mean & redshift-resolved globals, bulk halos, and $\Delta^2_{21}$ (`max 0.36%`).
  - **`cuda_fast_philox_vs_cpu_gsl`**: **`PARTIAL PASS / HMF TAIL INCONCLUSIVE`** — all ensemble-mean and all 5 redshift-resolved globals (`z = 11.5..9.5`, max `|CI| <= 0.389%`), bulk halo densities, $\Delta^2_{21}$ (`k_bins=17`, med `0.246%`, max `1.159%`), and **`16/18` HMF bins** pass strictly within `±3.0%`; `prog [10.25, 10.50)` is **`INCONCLUSIVE`** (`+1.264%`, `CI=[-1.090%, +3.687%]`) and `desc [10.75, 11.00)` (~`21.8` halos/box) **`FAILS` `±3.0%`** (`-3.407%`, `CI=[-5.908%, -0.823%]`, `d=-0.125`), motivating a high-mass tail spline check or `N=1024` follow-up.

---

## 3. Process Lifecycle, Cache Correctness, Soak & `compute-sanitizer` (`9eea7732`)

- **Fork Safety (`cuda_runtime.cu`, `cuda_mempool.cu`, `cuda_radiation.cu`)**: `pthread_atfork` + POSIX mutex + lock-free PID/fork check before mutex acquisition across all entry points and host-pointer invalidators, recording parent PID prior to the first `cudaGetDeviceCount` call. Tested for probe-only `fork()`, full-init `fork()` + `gc.collect()` + parent GPU recovery, and post-cleanup `fork()`. Recommends `multiprocessing` `"spawn"`; arbitrary multi-threaded `fork()` is unsupported, and GCC `libgomp` `N_THREADS>1` post-fork deadlocks are not fixed.
- **`RadiationFieldsSetup` Cache**: All 9 host arrays checked and hashed over exact active byte lengths (`(x_int_NXHII-1)` for diff arrays), invalidated across all 9 pointers, serialized under `g_rad_mu` across lookup+upload+emplace; concurrent in-process host threads running simultaneous simulations are explicitly unsupported (`cuda_api.h`, `cuda_radiation.cu`).
- **Soak & 4-Tool `compute-sanitizer` (`9eea7732`)**: `soak_100_iters_final.json` (`25,238 == 25,238`, `post_cleanup_alloc_minus_free=0`, `pool_used=pool_reserved=0`); `sanitizer_summary_final.json` (`0` errors in `memcheck --leak-check full` w/ `0 bytes leaked`, `initcheck`, `synccheck`, and `0 hazards` in `racecheck`).

---

## 4. Benchmarks (`9eea7732` & `4bc40215`) & Staged Porting Roadmap

- **Node `a1` key suites (`9eea7732`, `native_cuda_benchmarks_final.json`)**: `e_integral_192` `7.104s` vs `cpu_t16` `17.216s` (`2.42x`); `e_integral_384` `24.960s` vs `cpu_t16` `66.765s` (`2.67x`; `3.58x` vs `t8`); `l_integral_192` `3.320s` vs `cpu_t8` `7.151s` (`2.15x`); `dexm_esf_96` `0.871s` vs `cpu_t8` `2.861s` (`3.28x`); `chmf_sampler_96` Philox `1.773s` vs `cpu_t16` `5.032s` (`2.84x`).
- **Node `a4` large/MCG/FMA (`4bc40215`, NOT re-run on `9eea7732`)**: `e768` `94.743s` vs `590.890s` (`6.24x` / `10.98x` LC); `mcg192` `28.314s` (`cuda_t8`) vs `20.346s` (`cpu_t16`, `0.72x`); FMA `--fmad=true` within `0.40%` at $384^3$ (`89/89` Phase 1–3 tests pass).
- **Porting sequence (`portability.md`)**: PR 1 (shared validation + `philox_rng.cuh`) $\to$ PR 2 (pool + fork-safe runtime + cuFFT cache/`2F3`) $\to$ PR 3 (radiation + FP64 `SpinTemperatureBox` + emissivity) $\to$ PR 4 (`IonisationBox` + EDT + MHR00) $\to$ PR 5 (`CHMF-SAMPLER` + `DEXM-ESF` + `PerturbedHaloCatalog`).
