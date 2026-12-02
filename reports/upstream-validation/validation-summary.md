# Upstream Pre-Integration Validation Report: Native CUDA Backend (`cuda-native-v432`)

- **Target repository / branch**: `HainaHuang729/21cmFAST` branch `cuda-native-v432` (`4d0ac62c3b8b7ee04f84198b4e790d7f1b2afaba`, validated on local branch `validation/upstream-v432` with two targeted C/CUDA fixes applied and verified)
- **CPU Baseline**: `21cmfast/21cmFAST` `v4.3.2` (`e4bd43be6b87790e26f2b976b74b68c9a80e6222`)
- **Upstream References Audited**: `gpu-build-v4` (`6e749b58771aff7b7d5046f1b3f1c773b1c25dd1`), PR #622, PR #670 (`f303ad38834a30d050dfb2235dfb7f043f26ae46`)
- **Primary Compute Node**: `phy-gpus` Slurm node `a4` — AMD Ryzen Threadripper PRO 5975WX (32 cores / 64 logical CPUs, 251 GiB RAM), 2× NVIDIA RTX A6000 48 GiB (`sm_86`, Driver `565.57.01`, CUDA `12.6 V12.6.85`), GCC/G++ `13.3.0`, Python `3.12.3`, GSL `2.7`, FFTW `3.3.10`.
  - Auxiliary non-benchmark nodes: `a2` (identical 5975WX + 2× RTX A6000, used for fingerprint microbenchmark, post-fix 100-iter soak, PR #670 regression check, post-fix residency+Phase2) and `a9` (used for Philox validation, `compute-sanitizer`, and 128-seed ensemble).
  - External nodes audited: Mac host (CPU orchestrator only), Windows `amadeus` RTX 4090 (`NOT USED` — CFFI CUDA backend targets Linux), CUHK CHPC (`BLOCKED` — `/users/s1155206606` filesystem returned `Protocol not supported` on SSH login).

---

## Executive Verdict & Validation Matrix

| Phase | Scope | Status | Evidence & Key Notes |
| --- | --- | --- | --- |
| Phase 0 | Environment & Source Audit | **PASS** | [`environment.json`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/environment.json), [`source-comparison.md`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/source-comparison.md) |
| Phase 1 | 3-Config Suite (`build_cpu`, `build_cuda` off/on) | **PASS** | `build_cpu`: 21 passed, 86 skipped, 1 xfailed; `cuda_off`: 107 passed, 1 xfailed; `cuda_on`: 107 passed, 1 xfailed (ran pre-fix; post-fix `phase2`: 27/27 passed on `build_cuda`; post-fix `phase1+2+3`: 89/89 passed on `build_cuda_fmad_true`) |
| Phase 1 | `test_photoncons.py` Isolation (6 runs) | **PASS** | All 6 `standalone` & `after_phase2` runs across `cpu_only`, `cuda_off`, `cuda_on` exited 0 (`32 passed` on `cuda_on` after Phase 2) |
| Phase 1 | PR #670 Regressions (`48/16`, `96/32`, `HII_DIM=1`) | **PASS** | 5/5 pytest [`pr670_junit.xml`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/regression/pr670_junit.xml) + [`pr670_regressions.json`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/regression/pr670_regressions.json) |
| Phase 2 | `P21PhiloxRng` RNG Validation | **PASS** | [`philox_validation.json`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/rng/philox_validation.json) (`overall_status: PASS`), [`philox_junit.xml`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/rng/philox_junit.xml) |
| Phase 3 | CHMF-SAMPLER 32 / 64 / 128-seed Ensemble | **PASS (with HMF-tail CI caveat)** | [`summary_n128.json`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/ensemble/summary_n128.json) (`ENSEMBLE_RC=0`); all globals/halos/SFRD/PS within protocol tolerances; sparse massive HMF tail bins (`~27 halos/box`) have `<= 1.88%` mean diff with `±5.8–6.8%` Poisson 95% CIs |
| Phase 4 | Memory Safety, Residency, Fix & Re-verify | **PASS** | Fixed 2 real C/CUDA bugs (`cuda_radiation.cu` & `cuda_runtime.cu`); 8/8 residency tests pass ([`residency.log`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/memory/residency.log), with `N_THREADS=1` in forked child to isolate from `libgomp` fork deadlock) |
| Phase 4 | 100-Iteration Soak & Fingerprint Benchmark | **PASS** | [`soak_100_iters.json`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/memory/soak_100_iters.json): `post_cleanup_alloc_minus_free=0`, `pool_used=0`, `pool_reserved=0`; [`fingerprint_overhead.json`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/memory/fingerprint_overhead.json): `23–36 GB/s` |
| Phase 4 | CUDA `compute-sanitizer` (4 tools) | **PASS** | [`sanitizer_summary.json`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/memory/sanitizer_summary.json): `memcheck` 0 errors / 0 bytes leaked, `initcheck` 0 errors, `synccheck` 0 errors, `racecheck` 0 hazards |
| Phase 5 | Native CUDA Benchmarks (pinned `a4`, 7 suites) | **PASS** | [`native_cuda_benchmarks.json`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/benchmarks/native_cuda_benchmarks.json): up to `6.24x` end-to-end (`11.0x` lightcone) speedup on `768^3/256^3` |
| Phase 5 | Upstream ADACS PR #670 Isolated Build | **BLOCKED** | [`upstream_adacs_build.log`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/benchmarks/upstream_adacs_build.log): missing `meson`, `ninja`, `cmake`, `nanobind` in cluster environment |
| Phase 6 | FMA Ablation (`--fmad=false` vs `--fmad=true`) | **PASS** | [`fma_ablation.json`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/fma-ablation/fma_ablation.json) (`0.4%` runtime diff at $384^3$, identical extrema); `fmad=true` 89/89 Phase 1–3 tests pass |
| Phase 7 | Portability Assessment & Draft PR Docs | **PASS** | [`portability.md`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/portability.md), [`issue-update.md`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/issue-update.md), [`upstream-pr-addendum.md`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/upstream_pr_addendum.md) |

> **Verification Scope Precision Note**: All 107 tests in `tests/{test_global_evolution,test_cuda_phase1,test_cuda_phase2,test_cuda_phase3,test_photoncons}.py` plus all 6 `test_photoncons.py` isolation runs ran and passed on `build_cuda` (`--fmad=false`) prior to the two C/CUDA residency/fork fixes in `cuda_radiation.cu` and `cuda_runtime.cu`. After those final C/CUDA edits, `tests/test_cuda_memory_residency.py` (8/8 passed) and `tests/test_cuda_phase2.py` (27/27 passed) were re-run on `build_cuda`, `tests/test_cuda_phase{1,2,3}.py` (89/89 passed) passed on `build_cuda_fmad_true`, and Phase 3 (`128`-seed ensemble), Phase 4 soak (100 iterations), Phase 4 `compute-sanitizer`, Phase 5 (`a4` benchmarks), and Phase 6 FMA ablation all ran on the final patched source. Re-running `test_cuda_phase1.py`, `test_cuda_phase3.py`, and `test_photoncons.py` on the final `build_cuda` (`--fmad=false`) binary was **NOT RUN** as a standalone post-patch step, though `build_cuda_fmad_true` exercised the identical patched C/CUDA source across all 89 Phase 1–3 tests cleanly.

---

## 1. Phase 0: Upstream Source & Architecture Audit

Direct code inspection of `21cmfast/21cmFAST` `gpu-build-v4` (`6e749b5`) vs PR #670 (`f303ad38`) revealed substantial divergence (see [`source-comparison.md`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/source-comparison.md)):
- `gpu-build-v4` (`6e749b5`) is an August 2025 Meson/nanobind snapshot lacking `InitialConditions_gpu.cu`, full `SpinTemperatureBox.cu` / `IonisationBox.cu` drivers, and multi-method `Stochasticity.cu`, and still contains debug `printf`s and global stateful `curandState` allocations in `device_rng.cu`.
- PR #670 (`f303ad38`, stacked on `release-v4.2`) adds `InitialConditions_gpu.cu` (`subsample_box_packed_kernel`), `MapMass_gpu.cu` (2LPT + static pointer cache without content hashing), `filtering.cu` (with CPU fallback for `filter_type == 5`), and `SpinTemperatureBox.cu`, using synchronous `cudaMalloc`/`cudaFree` and compile-time `#if USE_CUDA`.
- Upstream `v4.3.2` commit `b9470850` removed `tests/test_minimize_memory.py` after `SpinTemperatureBox` refactoring (retained in `IonisationBox.c` for `kinetic_temperature`), explaining why `test_minimize_memory_on_global_evolution` does not exist verbatim in `v4.3.2`.

---

## 2. Phase 1: P0 Regression Matrix, PR #670 Failures & `photoncons` Isolation

1. **Three-Configuration Matrix** (on `a4`):
   - `build_cpu` (`USE_CUDA=0`, `ldd` confirms zero `libcudart`/`libcufft` linkage): `21 passed, 86 skipped, 1 xfailed` (`XFAIL` `X-INTEGRAL` expected).
   - `build_cuda` with `P21_USE_CUDA=0`: `107 passed, 1 xfailed` in `363.73s` (`cpu_only` runtime parity intact).
   - `build_cuda` with `P21_USE_CUDA=1`: `107 passed, 1 xfailed` in `343.07s`.
2. **Isolated & Post-Phase-2 `test_photoncons.py` Verification**:
   - All 6 runs (`standalone` and `after_phase2` across `cpu_only`, `cuda_off`, `cuda_on`) exited `0` (`5 passed` standalone, `32 passed` combined on `cuda_on`). No residual CUDA/global state contamination was observed.
3. **PR #670 Historical Failures (`tests/test_cuda_upstream_regressions.py`, `devel/run_pr670_regressions.py`)**:
   - `v4.2` ported `test_minimize_memory_on_global_evolution[L-INTEGRAL, E-INTEGRAL]` passed (`0.0 mK` diff; note `HII_DIM=1` intentionally uses CPU fallback by design: `gpu_kernel_runs_total=0`).
   - True 3D GPU-dispatched regressions (`48/16` and `96/32`, `N_THREADS=4`, `P21CudaStats` verifying `ic_runs=1, perturb_runs=24, emissivity_runs=24, radiation_update_runs=881, spin_temp_runs=24, ionization_runs=24, brightness_runs=24` at `96/32`):
     - `E-INTEGRAL` `MINIMIZE_MEMORY` True vs False: **`0.0 mK`** global $T_{21}$ max diff and **`0.0`** voxel relative RMS.
     - `E-INTEGRAL` (`96/32`) GPU vs CPU: `lowres_density_corr = 0.9999999999999761`, global $T_{21}$ max abs diff `0.00155 mK` (`rel_rms = 1.51e-5`), **exact global $T_{21}$ extrema index & redshift match** (`maxima z=[21.27, 8.55]`, `minima z=[13.03, 6.02]`), voxel $T_{21}$ rel RMS `1.68e-5`, $\Delta^2_{21}(k)$ median rel diff `2.55e-5` (max `9.88e-5`).
     - `CONST-ION-EFF` (`96/32`) GPU vs CPU: `lowres_density_corr = 0.9999999999999761`, global $T_{21}$ max abs diff `0.00254 mK`, **exact global $T_{21}$ extrema match** (`maxima z=[23.05, 11.03]`, `minima z=[16.68, 7.19]`), voxel $T_{21}$ rel RMS `2.55e-5`, $\Delta^2_{21}(k)$ max rel diff `1.08e-4`.

---

## 3. Phase 2: `P21PhiloxRng` RNG Validation

Validated `P21PhiloxRng` in `src/py21cmfast/src/cuda/cuda_sampler.cu` (distinct from `cuda_rng.cu`, which implements the 5 GSL IC PRNGs) using [`devel/validate_philox_rng.cu`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/devel/validate_philox_rng.cu), [`devel/run_philox_validation.py`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/devel/run_philox_validation.py), and [`tests/test_cuda_philox_rng.py`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/tests/test_cuda_philox_rng.py):
- **Known-Answer Tests (KAT)**: **3/3 official Random123 `Philox4x32-10` KAT vectors matched bitwise**, plus **0/1,000 mismatches** on randomized `(ctr, key)` KAT fuzz vectors.
- **Streams, Substacks & Carry**:
  - Bitwise identical outputs across launch block sizes `32, 64, 128, 512, 1024`.
  - `32,768` unique output blocks (`0` duplicates); cross-stream correlation `-0.0020` (`stream 0 vs 1`).
  - `256` distinct substreams (`0..255`), confirming 8-bit masking truncates `substream=256` to `0`.
  - Counter carry across `c0 = 0xFFFFFFFF -> 0` and wraparound at $2^{56}$ blocks (`72,057,594,037,927,936` blocks/substream) matched reference KATs and preserved `c1[31:24]` (`substream`) and `c2/c3` (`stream_id`).
- **Distributions**:
  - `uniform_1e7`: in `[0,1)`, `mean = 0.499882`, `var = 0.083345`, 1000-bin $\chi^2 = 1010.2$ ($p = 0.396$), KS $p = 0.123$.
  - `gaussian_1e6`: `mean = 0.00044`, `std = 1.00012`, KS $p = 0.827$, tail fractions $|Z|>3$ (`0.002716` vs `0.002700` expected) & $|Z|>4$ (`7.0e-5` vs `6.33e-5` expected).
  - `gaussian_tail` ($a \in \{0.0, 0.5, 1.0, 2.0, 4.0, 6.0\}$): KS $p \in [0.0061, 0.574]$, means/stds matching analytical truncated normal (`a=-1.0` follows `fabs(ugaussian())` half-normal semantics).
  - `poisson`: exact `0` at $\lambda = 0$ and $\lambda < 0$; $\lambda \in \{10^{-4}, 0.1, 1, 5, 15, 29.5, 29.999, 30.0, 30.001, 50, 100, 500, 10^3, 10^4, 10^5, 10^6\}$ all passed mean, dispersion ($\approx 0.998\text{–}1.006$), and $\chi^2$ checks seamlessly across the Knuth/PTRS threshold at $\lambda=30$.
- **Count/Emit & Seed Audit**: All 4 `SAMPLE_METHOD`s (`NUMBER-LIMITED`, `MASS-LIMITED`, `PARTITION`, `BINARY-SPLIT`) produced identical deterministic descendant (`54,420`) and progenitor counts on repeated runs with `halo_sampler_runs=3`. Shared upstream seed derivation `seed + (random_huge)(redshift * 1000)` (`Stochasticity.c:1129`) is documented (collides e.g. `(81033, 10.5)` with `(82033, 9.5)`).

---

## 4. Phase 3: Expanded `CHMF-SAMPLER` Statistical Ensemble (32 / 64 / 128 Seeds)

Executed pre-registered protocol [`ensemble/protocol.md`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/ensemble/protocol.md) on `a9` across `seeds = 81033..81160` ($96^3/32^3$, $L=84\text{ Mpc}$, `HALO_CATALOG_MEM_FACTOR=1.6` host buffer headroom to avoid upstream `Stochasticity.c:914` per-thread allocation overflow seen at `seed=81033` Thread 7 `282,293 > 278,213` without altering physics or RNG):

| Mode ($N=128$) | Median Compute (s) | Mean Compute (s) | Speedup vs CPU | Peak VRAM | Agreement Type |
| --- | --- | --- | --- | --- | --- |
| **A. `cpu_gsl`** (`v4.3.2` CPU GSL) | `8.628` | `8.688` | `1.00x` | `0.000 GiB` | Baseline |
| **B. `cuda_default`** (CUDA fields + CPU GSL) | `2.320` | `2.383` | `3.72x` | `2.468 GiB` | Deterministic numerical |
| **C. `cuda_fast_philox`** (CUDA + GPU Philox) | `1.813` | `1.862` | `4.76x` | `2.468 GiB` | Stochastic ensemble |

**Scientific Equivalence at $N = 128$ (`cuda_fast_philox` vs `cpu_gsl`, 10,000-resample 95% bootstrap CIs)**:

| Observable | CPU Mean $\pm$ SD | Philox GPU Mean $\pm$ SD | Rel Mean Diff | 95% Bootstrap CI | Unpaired Cohen's $d$ | Pre-Reg Threshold & Result |
| --- | --- | --- | --- | --- | --- | --- |
| Global $T_{21}$ | `-48.633 ± 0.758 mK` | `-48.576 ± 0.660 mK` | `+0.118%` | `[-0.058, +0.172] mK` (`[-0.12%, +0.36%]`) | `+0.081` | **PASS** ($\pm 0.5\text{ mK}, \pm 1\%, |d|<0.25$) |
| Global $x_{\mathrm{HI}}$ | `0.85721 ± 0.00195` | `0.85722 ± 0.00193` | `+0.001%` | `[-0.00011, +0.00013]` (`[-0.013%, +0.015%]`) | `+0.006` | **PASS** ($\pm 0.005, \pm 1\%, |d|<0.25$) |
| Global $T_s$ | `14.138 ± 0.124 K` | `14.138 ± 0.108 K` | `+0.004%` | `[-0.116%, +0.120%]` | `+0.005` | **PASS** ($\pm 1\%, |d|<0.25$) |
| `sfrd_acg` | `7.907e-11 ± 3.81e-12` | `7.895e-11 ± 3.58e-12` | `-0.150%` | `[-0.522%, +0.218%]` | `-0.032` | **PASS** ($\pm 2\%$) |
| $n_{\mathrm{halo}}$ ($z=9.5$ / $11.5$) | `3.130 Mpc^-3` (desc) | `3.130 Mpc^-3` (desc) | `-0.005%` / `-0.019%` | `[-0.025%, +0.016%]` / `[-0.058%, +0.020%]` | `-0.006` / `-0.016` | **PASS** ($\pm 2\%$) |
| $M_{\mathrm{tot}}/V$ ($z=9.5$ / $11.5$) | `9.949e8 Msun/Mpc^3` | `9.947e8 Msun/Mpc^3` | `-0.020%` / `+0.012%` | `[-0.074%, +0.034%]` / `[-0.067%, +0.092%]` | `-0.013` / `+0.007` | **PASS** ($\pm 2\%$) |
| $\Delta^2_{21}(k \in [0.1, 1.0])$ (17 bins) | — | — | Median `0.411%` | Max bin rel diff `2.242%` | — | **PASS** (med `< 2%`, max `< 5%`) |
| HMF bins ($\ge 20$ mean halos/box) | 10 bins ($z=9.5$), 8 bins ($z=11.5$) | — | Max `\|diff\|` `1.364%` ($z=9.5$), `1.878%` ($z=11.5$) | Up to `±6.82%` ($z=9.5$) / `±5.79%` ($z=11.5$) | Max $|d|=0.145$ | **Point est <3%; sparse tail CI > ±3%** |

**Transparent HMF Tail Analysis**: For both `cuda_default` (`GSL` stream) and `cuda_fast_philox`, every HMF mass bin down to `[10.00, 10.25)` ($z=9.5$) and `[9.75, 10.00)` ($z=11.5$) has its entire 95% bootstrap CI well inside $\pm 0.25\%$–$\pm 1.7\%$. In the rarest exponential-tail bins included by the `>= 20 halos/box` threshold (`[10.25, 10.50)` at $z=11.5$, mean `27` halos/box, $\sigma \approx 23.6\%$/box), intrinsic Poisson sample variance of two independent MC draws produces $\mathrm{SE}_\Delta \approx 2.95\%$ ($\mathrm{CI}_{95} \approx \pm 5.8\%$) even at $N=128$, while the actual mean discrepancies remain $+0.86\%$ ($d=+0.037$, `cuda_fast_philox`) and $+1.47\%$ (`cuda_default`).

---

## 5. Phase 4: Memory Safety, Residency Bug Fixes, Soak & Compute Sanitizer

### Two Real C/CUDA Bugs Found and Fixed
1. **fork() After Parent CUDA Initialization (`src/py21cmfast/src/cuda/cuda_runtime.cu`)**:
   - **Pre-fix reproducer**: `test_fork_after_cuda_init_behavior` crashed/deadlocked inside `[21cmFAST CUDA] cudaGetLastError() failed at cuda_rng.cu:508: initialization error` (`SIGKILL` timeout) when a child `fork()`ed after parent CUDA initialization attempted GPU execution.
   - **Root cause & fix**: Track `g_init_pid` (`getpid()`) and `g_fork_disabled`; in `is_forked_child_locked()`, `p21_cuda_ensure_init()`, `p21_cuda_is_available()`, `p21_cuda_get_stats()`, and `p21_cuda_cleanup()`, a forked child cleanly disables CUDA without invoking driver/runtime teardown on inherited handles, falling back safely to CPU.
   - **Operational caveat discovered**: If multi-threaded CPU OpenMP (`N_THREADS > 1`, e.g. from prior CPU fallback tests in the same process) ran in the parent before `fork()`, GCC `libgomp` itself deadlocks in the forked child on subsequent `N_THREADS > 1` parallel regions (`DeprecationWarning: This process is multi-threaded, use of fork() may lead to deadlocks in the child`). Running `N_THREADS=1` in the forked child cleanly verifies the CUDA fallback (`8/8` tests pass in `residency.log`); multi-threaded worker pools must use `multiprocessing` `"spawn"` (verified passing in `test_multiprocessing_spawn_workers`).
2. **Un-hashed `DeviceRadSetupCache` Key (`src/py21cmfast/src/cuda/cuda_radiation.cu`)**:
   - **Root cause & fix**: `acquire_rad_setup_cache` previously keyed `g_setup_cache` solely by pointer `m_xHII_low_box`, `num_pixels`, and `num_R` without content validation. Exported `p21_hash_host_bytes` via `cuda_common.cuh` / `cuda_mempool.cu` and stored/verified content hashes for `m_xHII_low_box`, `inverse_val_box`, `inverse_diff`, `freq_int_*_tbl`, and `freq_int_*_tbl_diff` in `DeviceRadSetupCache`, plus added in-place `freq_int_*_tbl` mutation assertions to `tests/test_cuda_memory_residency.py` (passing after rebuild).

### Verification Summary (`tests/test_cuda_memory_residency.py`, Soak, Sanitizer, Fingerprint)
- **Residency Pytest (`8 passed in 20.81s`)**: Covers in-place host mutation, ABA pointer reuse, reused/mutated `RadiationFieldsSetup`, cosmo/astro sweeps with CPU/GPU alternation + repeated cleanup, >32 cuFFT plan cache LRU eviction across non-cubic & odd layouts, registry LRU budget eviction, simulated low-VRAM clean CPU fallback, `spawn` multiprocessing workers, and `fork`-after-init fallback.
- **100-Iteration Alternating Soak (`a2`, [`soak_100_iters.json`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/memory/soak_100_iters.json))**:
  - `total_alloc_calls = 25,238`, `total_free_calls = 25,238` (**`post_cleanup_alloc_minus_free = 0`**).
  - After `p21_cuda_cleanup()` at both iteration 50 and iteration 100: `pool_used_current_bytes = 0`, `pool_reserved_current_bytes = 0`, `vram_used = 1,177.5 MiB` (0.0 MiB growth between iter 50 and 100; initial `277.5 -> 1,177.5 MiB` step reflects lazy cuFFT/CUDA context retention on first `CHMF-SAMPLER` run), `rss = 1,210.8 MiB` (`+8.71 MiB` total RSS delta from iter 0 baseline, 0.0 MiB from iter 50 to 100). Peak pool active: `2,343.5 MiB`, peak pool reserved: `2,432.0 MiB`, peak total VRAM: `3,611.5 MiB`.
- **CUDA `compute-sanitizer` (CUDA 12.6 `2024.3.0.0`, [`run_sanitizer_target.py`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/devel/run_sanitizer_target.py))**:
  - `--tool memcheck --leak-check full`: `0 errors`, `LEAK SUMMARY: 0 bytes leaked in 0 allocations`.
  - `--tool initcheck`: `0 errors`.
  - `--tool synccheck`: `0 errors`.
  - `--tool racecheck`: `0 hazards displayed (0 errors, 0 warnings)`.
- **Fingerprint CPU Overhead ([`fingerprint_overhead.json`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/memory/fingerprint_overhead.json))**:
  - Single-thread `gcc -Ofast` scan sustains `20.2–35.9 GB/s`: `0.037 ms` ($64^3$ f32), `0.79 ms` ($192^3$ f32), `2.50 ms` ($256^3$ f32), `9.23 ms` ($384^3$ f32), `22.79 ms` ($512^3$ f32), `78.99 ms` ($768^3$ f32), and `158.20 ms` ($768^3$ f64). Noticeable at $\ge 768^3$ per lookup.

---

## 6. Phase 5: Performance Benchmarks (Pinned Exclusively to Node `a4`)

All runs in [`native_cuda_benchmarks.json`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/benchmarks/native_cuda_benchmarks.json) ran pinned to `-w a4` (Threadripper PRO 5975WX 32-core / RTX A6000 48 GiB) with `>= 3`–`5` warm repeats plus cold timing:

| Suite | Best/Target CUDA (median total / compute) | Matched / Optimal Multi-Thread CPU (median total) | Speedup vs Matched / Best CPU | Peak VRAM | Notes & Telemetry |
| --- | --- | --- | --- | --- | --- |
| **E-INTEGRAL `192^3/64^3`** (`t8` GPU vs `t1,8,16,32` CPU) | `6.862s` (`ic=0.818s, lc=6.006s`, cold `7.232s`) | `t1`: `81.979s`, `t8`: `21.059s`, **`t16`: `17.363s`**, `t32`: `31.204s` | **3.07x** (`t8`) / **2.53x** (`t16`) / 11.95x (`t1`) | `884 MiB` | `hits=8,811`, `misses=0`, `d2h=1,185 MiB` |
| **E-INTEGRAL `384^3/128^3`** (`t8` GPU vs `t8,16,32` CPU) | `23.835s` (`ic=5.451s, lc=18.130s`, cold `24.031s`) | `t8`: `85.562s`, **`t16`: `66.524s`**, `t32`: `68.659s` | **3.59x** (`t8`) / **2.79x** (`t16`) | `3,264 MiB` | Lightcone-only: `3.52x` (`18.13s` vs `63.90s`) |
| **E-INTEGRAL `768^3/256^3`** (10-node lightcone probe) | `94.743s` (`ic=41.707s, lc=52.573s`, cold `94.384s`) | `t32`: **`590.890s`** (`ic=12.516s, lc=577.407s`) | **6.24x** total / **10.98x** lightcone | `21,640 MiB` | IC is `3.3x` slower on GPU (`3.5 GiB` H2D + `32.8 GiB` D2H); lightcone dominates total |
| **L-INTEGRAL `192^3/64^3`** | `3.285s` (`ic=0.809s, lc=2.440s`) | `t8`: `6.793s`, **`t16`: `6.373s`** | **2.07x** (`t8`) / **1.94x** (`t16`) | `756 MiB` | `hits=2,785`, `d2h=276 MiB` |
| **DEXM-ESF `96^3/32^3`** | `0.864s` (`ic=0.170s, lc=0.683s`) | **`t8`: `2.778s`**, `t16`: `2.975s` | **3.22x** (`t8`) | `354 MiB` | `hits=902`, `d2h=9.1 MiB` |
| **CHMF-SAMPLER `96^3/32^3`** (Philox vs GSL vs CPU) | Philox `1.750s`, GSL `2.022s` | `t8`: `5.603s`, **`t16`: `4.742s`** | **2.71x** (`t16`) / **3.20x** (`t8`) | `1,414 MiB` (Philox) / `514 MiB` (GSL) | Philox eliminates `174 MiB` H2D halo transfer |
| **ACG/MCG Mini-Halos `192^3/64^3`** (`CLASS` + `FLUCTS`) | `cuda_t8`: `28.314s` (`ic=0.827s, lc=27.458s`, cold `42.261s`) | `t8`: `33.338s`, **`t16`: `20.346s`** (`ic=1.434s, lc=18.883s`) | `1.18x` (`t8`) / **0.72x** (`t16`) | `724 MiB` | All 9 steps hit GPU kernels, yet remaining host CLASS/MCG/lightcone steps benefit from `N_THREADS=16` & incur `909 MiB` D2H |

- **Upstream ADACS PR #670 Isolated Comparison**: **BLOCKED** on `phy-gpus` because `meson`, `ninja`, `cmake`, and `nanobind` are not installed (`upstream_adacs_build.log`).

---

## 7. Phase 6: FMA Ablation (`--fmad=false` vs `--fmad=true`, Pinned to `a4`)

Measured on `a4` via [`devel/run_fma_ablation.py`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/devel/run_fma_ablation.py) ([`fma_ablation.json`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/fma-ablation/fma_ablation.json)):
- **`build_cuda_fmad_true` Pytest**: `tests/test_cuda_phase1.py`, `test_cuda_phase2.py`, `test_cuda_phase3.py` -> **`89 passed in 272.17s`** ([`fmad_true_pytest.log`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/fma-ablation/fmad_true_pytest.log)).
- **Runtime comparison (3 warm repeats)**:
  - `e_integral_192`: `6.815s` (`--fmad=false`) vs `6.816s` (`--fmad=true`).
  - `e_integral_384`: `23.515s` (`--fmad=false`) vs `23.421s` (`--fmad=true`, `-0.40%`).
- **Accuracy vs CPU reference (`--fmad=false` / `--fmad=true`)**:
  - `global_t21_extrema_match`: `true` / `true` across all 4 benchmarks (`e192`, `e_integral` `48/16`, `const_ion_eff` `48/16`, `e384`).
  - `e192` `lowres_density_corr`: `0.9999999999999672` / `0.9999999999999677`.
  - `e384` `voxel_bt_rel_rms`: `7.77e-5` / `7.98e-5`; `global_t21_max_abs_mK`: `0.001364 mK` / `0.001364 mK`; `ps_median_rel_diff`: `4.82e-6` / `4.81e-6`.
- **Assessment**: Global `--fmad=false` is **not strictly required** for accuracy on `sm_86`, nor does it carry a meaningful speed penalty (`<= 0.4%`). Retaining `--fmad=false` (or restricting non-FMA intrinsics to IC/filter/ODE kernels if strict cross-GPU IEEE reproducibility is desired) is safe.

---

## 8. Draft PR Readiness & Open Issues

**Readiness**: Ready for an **Upstream Draft PR / Component Porting Proposal** grounded in Meson/nanobind modularization (see [`portability.md`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/portability.md)), with these transparent caveats documented:
1. Two newly identified C/CUDA fixes (`cuda_radiation.cu` `DeviceRadSetupCache` content hashing and `cuda_runtime.cu` post-`fork()` safe CPU fallback) are committed on `validation/upstream-v432` alongside the new validation tests and scripts; `cuda-native-v432` should cherry-pick these fixes before upstream submission.
2. Direct execution benchmarking of ADACS PR #670 could not run on `phy-gpus` due to missing `meson`/`ninja`/`nanobind` (`BLOCKED`).
3. At `DIM=768`, GPU InitialConditions (`41.7s` vs `12.5s` 32-core CPU) and full-buffer host hashing (`79 ms` f32 / `158 ms` f64) represent clear optimization targets for future PRs.
4. For `USE_MCGS=True` (`CLASS` + `FLUCTS`) mini-halo runs, setting `N_THREADS=16` rather than `8` maximizes CPU+GPU hybrid throughput (`mcg192` `cuda_t8` `28.31s` vs `cpu_t16` `20.35s`).
5. Sparse massive HMF tail bins (`~27 halos/box`) exceed $\pm 3.0\%$ single-bin bootstrap CI width at $N=128$ due to intrinsic Poisson variance while mean differences remain $\le 1.88\%$.
