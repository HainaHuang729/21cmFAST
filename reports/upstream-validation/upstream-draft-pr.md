# Upstream Draft PR Template (Ready to Paste)

> **Target Branch / PR Branch**: Open from `HainaHuang729:pr/cuda-native-v432-draft` against `21cmfast/21cmFAST:main` (reference `gpu-build-v4`, PR `#622`, PR `#670`, and Draft PR `#842` `build/meson-nanobind`).
> **Repo Hygiene**: `pr/cuda-native-v432-draft` contains ONLY C/CUDA backend code, hardening fixes, and tests (no raw logs, JUnit XMLs, or large JSON dumps); all full raw evidence is linked on [`validation/upstream-v432`](https://github.com/HainaHuang729/21cmFAST/tree/validation/upstream-v432/reports/upstream-validation).

---

## Suggested PR Title

```text
[Draft] Native C/CUDA + cuFFT GPU Backend Validation & Staged Meson/nanobind Porting Proposal (v4.3.2)
```

---

## Suggested PR Body (Markdown)

```markdown
## Summary

This Draft PR shares the source, test suite, and empirical validation of a native C/CUDA + cuFFT GPU backend developed against `21cmFAST v4.3.2` (`e4bd43be`), intended to support upstream GPU integration (`gpu-build-v4`, #622, #670) alongside the ongoing Meson + nanobind build migration (#842).

Rather than proposing to replace upstream's Meson + nanobind build system with CFFI (`build_cffi.py`), this PR accompanies a **5-stage component extraction roadmap** so validated C/CUDA subsystems (stateless Philox4x32-10 RNG, stream-ordered CUDA memory pool, content-hashed residency registry, cuFFT LRU plan cache + `filter_type == 5` (`2F3`), batched radiation shells, `SpinTemperatureBox`, `IonisationBox` + MHR00 recombinations, DEXM-ESF, and opt-in `CHMF-SAMPLER`) can be ported incrementally into upstream's `meson.build` targets behind `cuda_api.h`.

All full raw validation artifacts (logs, JUnit XMLs, Compute Sanitizer traces, raw 128- & 512-seed JSONs, component portability matrix, and stage protocols) are hosted on the companion validation branch:
**https://github.com/HainaHuang729/21cmFAST/tree/validation/upstream-v432/reports/upstream-validation**

- [`validation-summary.md`](https://github.com/HainaHuang729/21cmFAST/blob/validation/upstream-v432/reports/upstream-validation/validation-summary.md) — Commit-attributed verification report (`PASS` / `FAIL` / `INCONCLUSIVE` / `BLOCKED` / `NOT RUN`)
- [`portability.md`](https://github.com/HainaHuang729/21cmFAST/blob/validation/upstream-v432/reports/upstream-validation/portability.md) — 10-component Meson/nanobind extraction assessment
- [`protocol_stage2_n512.md`](https://github.com/HainaHuang729/21cmFAST/blob/validation/upstream-v432/reports/upstream-validation/ensemble/protocol_stage2_n512.md) & [`stage2_summary_n512.json`](https://github.com/HainaHuang729/21cmFAST/blob/validation/upstream-v432/reports/upstream-validation/ensemble/stage2_summary_n512.json) ([`stage2_raw_512seed.json`](https://github.com/HainaHuang729/21cmFAST/blob/validation/upstream-v432/reports/upstream-validation/ensemble/stage2_raw_512seed.json))
- [`philox_validation_final.json`](https://github.com/HainaHuang729/21cmFAST/blob/validation/upstream-v432/reports/upstream-validation/rng/philox_validation_final.json) & [`sanitizer_summary_final.json`](https://github.com/HainaHuang729/21cmFAST/blob/validation/upstream-v432/reports/upstream-validation/memory/sanitizer_summary_final.json)

---

## Key Capabilities & Contrast with PR #670 (`f303ad38`)

- **Runtime + Compile-Time Toggle**: Zero CUDA linkage when built with GPU disabled (`ldd` clean); runtime toggle (`USE_CUDA`, `P21_USE_CUDA`, `CUDA_FAST_HALO_SAMPLER`) and kernel call counters (`P21CudaStats`) when compiled with CUDA.
- **Stream-Ordered Memory Pool & Content-Hashed Residency Registry** (`cuda_mempool.cu`): Uses `cudaMallocFromPoolAsync` and full-buffer 4-lane fingerprinting (`p21_hash_host_bytes`) bounded at `min(total_vram / 2, 4 GiB)` instead of per-stage `cudaMalloc`/`cudaFree` or un-hashed static pointer caches.
- **cuFFT 32-Entry LRU Plan Cache & All 6 Filters** (`cuda_cufft.cu`): Reuses padded/unpadded R2C/C2R plans across radii/redshifts and evaluates `filter_type == 5` (`SPHERICAL_SHELL_MULTIPLE_SCATTERING`, `2F3`) directly on GPU.
- **Full-Pipeline Coverage**: `InitialConditions` (GSL-exact IC PRNGs in `cuda_rng.cu`), `PerturbedField` (`LINEAR`/`ZELDOVICH`/`2LPT`), Eulerian/Lagrangian `EmissivityFields`, batched multi-shell `RadiationFields`, `SpinTemperatureBox`, `IonisationBox` (+ `IONISE_ENTIRE_SPHERE` EDT + MHR00 inhomogeneous recombinations), `BrightnessTemp`, `DEXM-ESF`, `PerturbedHaloCatalog`, and opt-in 4-method `CHMF-SAMPLER` (`NUMBER-LIMITED`, `MASS-LIMITED`, `PARTITION`, `BINARY-SPLIT`) backed by stateless `P21PhiloxRng` (`cuda_sampler.cu`).

---

## Validation Summary (RTX A6000 48 GiB `sm_86`, CUDA 12.6, Threadripper PRO 5975WX)

### 1. P0 Matrix, PR #670 Regressions & GPU Dispatch (`9eea7732`, Default `--fmad=false`)
- **8-File P0 Test Matrix** (`test_global_evolution.py`, `test_cuda_phase{1,2,3}.py`, `test_photoncons.py`, `test_cuda_upstream_regressions.py`, `test_cuda_philox_rng.py`, `test_cuda_memory_residency.py`):
  - CPU-only build (`USE_CUDA=0`, `P21_USE_CUDA=0`): `23 passed, 100 skipped, 1 xfailed` (`90.39s`).
  - CUDA build with GPU disabled (`P21_USE_CUDA=0`): `123 passed, 1 xfailed` (`427.73s`).
  - CUDA build with GPU enabled (`P21_USE_CUDA=1`): `123 passed, 1 xfailed` (`404.62s`; `--fmad=true` Phase 1–3 passed `89/89` on `4bc40215`).
- **GPU Dispatch Telemetry** (`gpu_dispatch_audit_final.json`): Confirms `0` GPU calls when disabled and real GPU kernel execution (`ic_runs`, `spin_temp_runs`, `ionization_runs`, `halo_sampler_runs`, `halo_dexm_runs`) when enabled.
- **`test_photoncons.py` Isolation**: All 6 standalone and post-Phase-2 runs (`4d0ac62`) plus all 3 `final_*` matrix runs (`9eea7732`) passed cleanly.
- **PR #670 Scenarios** (`tests/test_cuda_upstream_regressions.py` with strict `rtol=0.0, atol=0.1` and aligned finite `k`-bins > 0; `96^3/32^3` telemetry from `4d0ac62` in `pr670_regressions.json`):

| Scenario (`96^3 / 32^3`) | Lowres Density Corr | Global $T_{21}$ Max Abs Diff | Global $T_{21}$ Extrema Match | Voxel $T_{21}$ Rel RMS | $\Delta^2_{21}(k)$ Max Rel Diff | `MINIMIZE_MEMORY` Delta |
| --- | --- | --- | --- | --- | --- | --- |
| `E-INTEGRAL` | `0.9999999999999761` | `0.00155 mK` | **Exact** (`max z=[21.27, 8.55]`, `min z=[13.03, 6.02]`) | `1.68e-5` | `9.88e-5` | `0.000 mK` (`0.0` voxel RMS) |
| `CONST-ION-EFF` | `0.9999999999999761` | `0.00254 mK` | **Exact** (`max z=[23.05, 11.03]`, `min z=[16.68, 7.19]`) | `2.55e-5` | `1.08e-4` | — |

### 2. Stateless `P21PhiloxRng` RNG Validation (`9eea7732`)
- **Direct Production KATs**: Extracts verbatim `struct P21PhiloxRng` from `cuda_sampler.cu` (`SHA256: edd5905dfc5e0044c860f522598c625fc58bb8ff74dfdf810c4054b4623b3963`); **3/3 official** and **1,000/1,000 random** `Philox4x32-10` vectors match bitwise (`0` mismatches).
- **Layout, Carry & Coverage**: 56-bit block counter (`2^56` blocks per substream), 8-bit `substream` (`0..255`, masked `& 0xFFU`; production samplers restricted via `static_assert` to `{0, 1}`), 64-bit `stream_id`; bitwise invariant across launch block sizes `32..1024`; passed Uniform ($10^7$), Gaussian + extreme tails ($a \in [0, 6]$), Poisson ($\lambda \in [0, 10^6]$ across Knuth/PTRS threshold $\lambda=30$), and 2-pass count/emit determinism across all 4 `SAMPLE_METHOD`s.

### 3. Expanded `CHMF-SAMPLER` Statistical Ensemble (Stage 1 `N=128` & Stage 2 `N=512`)
Fixed `96^3 / 32^3`, $L=84\text{ Mpc}$, `HALO_CATALOG_MEM_FACTOR=1.6` (host buffer headroom for upstream `Stochasticity.c:914` per-thread allocation sizing without altering physics/RNG), paired-seed ratio-of-means bootstrap CIs (10,000 resamples propagating CPU denominator uncertainty), and unchanged `±3.0%` HMF tolerance:

- **Stage 2 `N = 512` (`seeds 81033..81544`, `8573a1ff` [C/CUDA identical to `9eea7732`])**:
  - Median Compute Time: `7.352s` (`cpu_gsl`) $\to$ `2.231s` (`cuda_default`, **`3.29x`**) $\to$ `1.786s` (`cuda_fast_philox`, **`4.12x`**, `1.41 GiB` VRAM).
  - **`cuda_default_vs_cpu_gsl` (`USE_CUDA=True`, CPU GSL sampler)**: **`PASS`** — `18/18` HMF bins satisfy `±3.0%` 95% CI, plus all mean & 5-node redshift-resolved globals, bulk halo densities, and $\Delta^2_{21}$.
  - **`cuda_fast_philox_vs_cpu_gsl` (`CUDA_FAST_HALO_SAMPLER=True`)**: **`PARTIAL PASS / HMF TAIL INCONCLUSIVE`** — all ensemble-mean and all 5 redshift-resolved globals (`z = 11.5..9.5` for $T_{21}, x_{\mathrm{HI}}, T_s, \mathrm{SFRD}$, max `|CI| <= 0.389%`), bulk halo densities, $\Delta^2_{21}(k\in[0.1,1.0])$ (`med 0.246%`, `max 1.159%`), and **`16/18` HMF bins** pass strictly within `±3.0%`; however, **`halo_prog_z11p5 [10.25, 10.50)` is `INCONCLUSIVE`** (`+1.264%`, `95% CI = [-1.090%, +3.687%]`) and **`halo_desc_z9p5 [10.75, 11.00)` (~`21.8` halos/box) `FAILS` `±3.0%`** (`-3.407%`, `95% CI = [-5.908%, -0.823%]`, `d=-0.125`), kept transparently as an open item below.

### 4. Memory Safety, Process Lifecycle & `compute-sanitizer` (`9eea7732`)
- **CUDA `compute-sanitizer` (CUDA 12.6, `sanitizer_summary_final.json`)**: `memcheck --leak-check full` (`0 errors`, `0 bytes leaked in 0 allocations`), `initcheck` (`0 errors`), `synccheck` (`0 errors`), `racecheck` (`0 hazards`).
- **100-Iteration Alternating Soak (`soak_100_iters_final.json`)**: `25,238` allocs == `25,238` frees (`post_cleanup_alloc_minus_free = 0`), `pool_used = pool_reserved = 0` after `p21_cuda_cleanup()`.
- **Fork & Cache Hardening**:
  - `cuda_runtime.cu` / `cuda_mempool.cu`: `pthread_atfork` + POSIX mutex + lock-free PID/fork checks before mutex acquisition across all runtime entry points and host-pointer invalidators, recording PID before the first `cudaGetDeviceCount` call (tested on probe-only `fork()`, full-init `fork()` + `gc.collect()` + parent GPU recovery, and post-cleanup `fork()`).
  - `cuda_radiation.cu` / `cuda_api.h`: Validates all 9 `RadiationFieldsSetup` host arrays, hashes exact active byte lengths (`x_int_NXHII - 1` for diff arrays), invalidates all 9 host pointers, and holds `g_rad_mu` across lookup+upload+emplace.

### 5. Single-Node Multi-Thread CPU vs. CUDA Benchmarks
Key suites verified on node `a1` at `9eea7732` (`native_cuda_benchmarks_final.json`); `768^3` probe, `mcg_minihalos_192`, and FMA ablation retained from `4bc40215` on `a4` (`native_cuda_benchmarks.json`, `fma_ablation.json`):

| Suite (Commit / Node) | CUDA (median total) | Best CPU Baseline (median total) | Speedup vs Best CPU | Peak VRAM | Key Observation |
| --- | --- | --- | --- | --- | --- |
| `E-INTEGRAL` `192^3/64^3` (`9eea7732` / `a1`) | `7.104s` (`t8`) | `17.216s` (`t16`; `t8=21.32s`, `t1=83.08s`) | **2.42x** (`3.00x` `t8`) | `884 MiB` | `t32` CPU regresses (`32.65s`) from memory contention |
| `E-INTEGRAL` `384^3/128^3` (`9eea7732` / `a1`) | `24.960s` (`t8`) | `66.765s` (`t16`; `t8=89.39s`) | **2.67x** (`3.58x` `t8`) | `3.19 GiB` | Lightcone dominates runtime |
| `L-INTEGRAL` `192^3/64^3` (`9eea7732` / `a1`) | `3.320s` (`t8`) | `7.151s` (`t8`; `t16=7.35s`) | **2.15x** | `756 MiB` | Clean multi-thread scaling |
| `DEXM-ESF` `96^3/32^3` (`9eea7732` / `a1`) | `0.871s` (`t8`) | `2.861s` (`t8`; `t16=3.05s`) | **3.28x** | `354 MiB` | Low H2D/D2H overhead |
| `CHMF-SAMPLER` `96^3/32^3` (`9eea7732` / `a1`) | `1.773s` (Philox) / `2.051s` (GSL) | `5.032s` (`t16`; `t8=5.81s`) | **2.84x** (`3.28x` `t8`) | `1.38 GiB` | Philox avoids `174 MiB` H2D halo upload |
| `E-INTEGRAL` `768^3/256^3` 10-node LC (`4bc40215` / `a4`) | `94.743s` (`t16`) | `590.890s` (`t32`) | **6.24x** (**10.98x** LC) | `21.13 GiB` | IC `0.30x` (`41.7s` vs `12.5s`) due to host GSL PRNG + `3.5 GiB` H2D / `32.8 GiB` D2H |
| `ACG/MCG` `192^3/64^3` `CLASS+FLUCTS` (`4bc40215` / `a4`) | `28.314s` (`cuda_t8`) | `20.346s` (`cpu_t16`; `t8=33.34s`) | `1.18x` (`t8`) / `0.72x` (`t16`) | `724 MiB` | Host-remaining CLASS/MCG steps need `N_THREADS=16` |

---

## Known Limitations & Open Items (Explicitly Preserved)

- **Opt-In `CUDA_FAST_HALO_SAMPLER` High-Mass Tail (`-3.41%` bin deficit at `N = 512`)**: While default `USE_CUDA=True` (CPU GSL halo sampler) passes `18/18` HMF bins at $N=512$ and `CUDA_FAST_HALO_SAMPLER=True` matches CPU across all mean & redshift-resolved globals, $\Delta^2_{21}(k)$, bulk halo densities, and `16/18` HMF bins, bin `halo_desc_z9p5 [10.75, 11.00)` (~`21.8` halos/box) shows `-3.407%` (`95% CI = [-5.908%, -0.823%]`) and `halo_prog_z11p5 [10.25, 10.50)` is `INCONCLUSIVE` (`+1.264%`, `CI=[-1.090%, +3.687%]`). Kept open for high-mass spline/tail investigation (`sample_dndm_inv_dev` vs `Stochasticity.c`) or `N = 1024` follow-up before enabling `CUDA_FAST_HALO_SAMPLER` by default.
- **Process & Concurrency Boundaries**: `multiprocessing` `"spawn"` is recommended and supported; arbitrary multi-threaded `fork()` and concurrent in-process simulations across multiple host threads are unsupported, and GCC `libgomp` `N_THREADS > 1` post-fork deadlocks are external to CUDA and not fixed by `cuda_runtime.cu`.
- **Blocked Comparison**: Direct ADACS PR #670 benchmark comparison on `phy-gpus` is **BLOCKED** by missing `meson`, `ninja`, `cmake`, and `nanobind` (`upstream_adacs_build_final.log`).
- **Large-Box Optimization Targets**: Replacing full-buffer host hashing (`79 ms` f32 at $768^3$, `4bc40215`) with dirty-bit tracking and avoiding $768^3$ IC host/device round-trips.

---

## Reviewer Checklist

- [x] `v4.3.2` CPU behavior preserved when CUDA is disabled or uncompiled (`ldd` zero CUDA linkage).
- [x] Stateless `P21PhiloxRng` bitwise-verified against Random123 KATs directly from `cuda_sampler.cu`.
- [x] `compute-sanitizer` (`memcheck`, `initcheck`, `synccheck`, `racecheck`) and 100-iteration soak clean at `9eea7732`.
- [ ] **Open**: `CUDA_FAST_HALO_SAMPLER` `desc [10.75, 11.00)` `-3.41%` high-mass HMF tail investigation (`N=512`).
- [ ] **Blocked on cluster**: Direct runtime comparison vs. ADACS PR #670 / #842 (ready for maintainer Meson environment).
```
