# Upstream Draft PR Template (Ready to Paste)

> **Usage Note**: Copy the PR Title and PR Body below when opening an upstream Draft PR on `21cmfast/21cmFAST` (recommended base branch: `main` for discussion or incremental extraction into `gpu-build-v4` / successor Meson+nanobind feature branches).
> **Build System Position**: This proposal does **NOT** replace `21cmfast/21cmFAST`'s Meson + nanobind architecture with CFFI (`build_cffi.py`). All CUDA subsystems live behind clean `extern "C"` boundaries (`cuda_api.h`) intended for staged extraction into `meson.build` targets.

---

## Suggested PR Title

```text
[Draft] Native C/CUDA + cuFFT GPU Backend Validation & Staged Meson/nanobind Porting Proposal (v4.3.2)
```

---

## Suggested PR Body (Markdown)

```markdown
## Summary

This Draft PR shares the source, test suite, and empirical pre-integration validation results of a native C/CUDA + cuFFT GPU backend developed against `21cmFAST v4.3.2` (`e4bd43be`), with the goal of supporting and accelerating upstream ADACS GPU integration (`gpu-build-v4` / #622 / #670).

Rather than proposing a wholesale replacement of upstream's Meson + nanobind build system with CFFI, this Draft PR accompanies a **5-stage component extraction roadmap** (`reports/upstream-validation/portability.md`) so validated C/CUDA subsystems (stateless Philox4x32-10 RNG, async CUDA memory pool, content-hashed residency registry, cuFFT LRU plan cache + `filter_type == 5` (`2F3`), batched radiation shells, `SpinTemperatureBox`, `IonisationBox` + MHR00 recombinations, and GPU `CHMF-SAMPLER`) can be ported cleanly into upstream's Meson targets.

Full raw JSON telemetry, JUnit XMLs, logs, and component assessments are indexed in `reports/upstream-validation/README.md`.

---

## Key Capabilities & Contrast with PR #670 (`f303ad38`)

- **Runtime + Compile-Time Toggle**: Zero CUDA linkage when built with GPU disabled; runtime toggle (`USE_CUDA`, `P21_USE_CUDA`, `CUDA_FAST_HALO_SAMPLER`) and kernel call counters (`P21CudaStats`) when compiled with CUDA.
- **Stream-Ordered Memory Pool & Content-Hashed Residency Registry** (`cuda_mempool.cu`): Uses `cudaMallocFromPoolAsync` and full-buffer 4-lane fingerprinting (`p21_hash_host_bytes`) bounded at `min(total_vram / 2, 4 GiB)` instead of per-stage `cudaMalloc`/`cudaFree` or un-hashed static pointer caches.
- **cuFFT 32-Entry LRU Plan Cache & All 6 Filters** (`cuda_cufft.cu`): Reuses padded/unpadded R2C/C2R plans across radii/redshifts and evaluates `filter_type == 5` (`SPHERICAL_SHELL_MULTIPLE_SCATTERING`, `2F3`) directly on GPU.
- **Full-Pipeline Coverage**: `InitialConditions` (GSL-exact PRNGs in `cuda_rng.cu`), `PerturbedField` (`LINEAR`/`ZELDOVICH`/`2LPT`), Eulerian/Lagrangian `EmissivityFields`, batched multi-shell `RadiationFields`, `SpinTemperatureBox`, `IonisationBox` (+ `IONISE_ENTIRE_SPHERE` EDT + MHR00 inhomogeneous recombinations), `BrightnessTemp`, `DEXM-ESF`, `PerturbedHaloCatalog`, and opt-in 4-method `CHMF-SAMPLER` (`NUMBER-LIMITED`, `MASS-LIMITED`, `PARTITION`, `BINARY-SPLIT`) backed by stateless `P21PhiloxRng` (`cuda_sampler.cu`).

---

## Validation Summary (RTX A6000 48 GiB `sm_86`, CUDA 12.6, Threadripper PRO 5975WX)

### 1. Functional Regressions & Historical PR #670 Scenarios (`9eea7732`)
- **Final 3-Config 8-File P0 Matrix** (`test_global_evolution.py`, `test_cuda_phase{1,2,3}.py`, `test_photoncons.py`, `test_cuda_upstream_regressions.py`, `test_cuda_philox_rng.py`, `test_cuda_memory_residency.py`, default `--fmad=false`):
  - CPU-only build (`USE_CUDA=0`, `P21_USE_CUDA=0`): `23 passed, 100 skipped, 1 xfailed` (`90.39s`).
  - CUDA build with GPU disabled (`P21_USE_CUDA=0`): `123 passed, 1 xfailed` (`427.73s`).
  - CUDA build with GPU enabled (`P21_USE_CUDA=1`): `123 passed, 1 xfailed` (`404.62s`; `--fmad=true` Phase 1–3 passed `89/89` on `4bc40215`).
- **GPU Dispatch Telemetry** (`gpu_dispatch_audit_final.json`): Confirms `0` GPU calls when disabled and real GPU kernel execution (`ic_runs`, `spin_temp_runs`, `ionization_runs`, `halo_sampler_runs`, `halo_dexm_runs`) when enabled.
- **`test_photoncons.py` Isolation**: All 6 standalone and post-Phase-2 runs (`4d0ac62`) plus all 3 `final_*` matrix runs (`9eea7732`) passed cleanly.
- **PR #670 Failure Scenarios** (`tests/test_cuda_upstream_regressions.py` with strict `rtol=0.0, atol=0.1` and aligned finite `k`-bins > 0; `devel/run_pr670_regressions.py` on `4d0ac62`):
  - Ported `v4.2` `test_minimize_memory_on_global_evolution` (`HII_DIM=1`, CPU fallback by design): `0.0 mK` diff.
  - True 3D GPU-dispatched `96^3 / 32^3` lightcones (`P21CudaStats`: `ic_runs=1, perturb_runs=24, radiation_update_runs=881, spin_temp_runs=24, ionization_runs=24`):

| Scenario (`96^3 / 32^3`) | Lowres Density Corr | Global $T_{21}$ Max Abs Diff | Global $T_{21}$ Extrema Match | Voxel $T_{21}$ Rel RMS | $\Delta^2_{21}(k)$ Max Rel Diff | `MINIMIZE_MEMORY` Delta |
| --- | --- | --- | --- | --- | --- | --- |
| `E-INTEGRAL` | `0.9999999999999761` | `0.00155 mK` | **Exact** (`max z=[21.27, 8.55]`, `min z=[13.03, 6.02]`) | `1.68e-5` | `9.88e-5` | `0.000 mK` (`0.0` voxel RMS) |
| `CONST-ION-EFF` | `0.9999999999999761` | `0.00254 mK` | **Exact** (`max z=[23.05, 11.03]`, `min z=[16.68, 7.19]`) | `2.55e-5` | `1.08e-4` | — |

### 2. Stateless `P21PhiloxRng` RNG Validation (`cuda_sampler.cu`)
- **Random123 Bitwise KATs**: **3/3 official** and **1,000/1,000 random** `Philox4x32-10` vectors matched bitwise (`0` mismatches).
- **Invariance & Carry**: Bitwise invariant across block sizes `32..1024`; clean 56-bit counter carry and $2^{56}$ wraparound preserving 8-bit `substream` (`0..255`, wrapping `256 -> 0`) and 64-bit `stream_id`.
- **Distributions & Samplers**: Passed Uniform ($10^7$), Gaussian + extreme tails ($a \in [0, 6]$), Poisson ($\lambda \in [0, 10^6]$ across Knuth/PTRS threshold $\lambda=30$), and 2-pass count/emit reproducibility across all 4 `SAMPLE_METHOD`s.

### 3. Expanded `CHMF-SAMPLER` Statistical Ensemble (Stage 1 `N=128` & Stage 2 `N=512`)
Fixed `96^3 / 32^3`, $L=84\text{ Mpc}$, `HALO_CATALOG_MEM_FACTOR=1.6` (host buffer headroom to avoid upstream `Stochasticity.c:914` overflow without changing physics/RNG), using paired-seed ratio-of-means bootstrap CIs (10,000 resamples) and an unchanged `±3.0%` HMF tolerance:

- **Stage 2 `N = 512` (`seeds 81033..81544`, `8573a1ff` [C/CUDA = `9eea7732`])**:
  - Median Compute Time: `7.352s` (`cpu_gsl`) $\to$ `2.231s` (`cuda_default`, **`3.29x`**) $\to$ `1.786s` (`cuda_fast_philox`, **`4.12x`**, `1.41 GiB` VRAM).
  - **`cuda_default_vs_cpu_gsl`**: **`PASS`** — `18/18` HMF bins pass `±3.0%` 95% CI, plus all mean & redshift-resolved globals, bulk halos, and $\Delta^2_{21}$.
  - **`cuda_fast_philox_vs_cpu_gsl`**: **`PARTIAL PASS / HMF TAIL INCONCLUSIVE`** — all ensemble-mean and all 5-node redshift-resolved globals ($T_{21}, x_{\mathrm{HI}}, T_s, \mathrm{SFRD}$, max `|CI| <= 0.389%`), bulk halos, $\Delta^2_{21}(k\in[0.1,1.0])$ (`med 0.246%`, `max 1.159%`), and `16/18` HMF bins pass; `prog [10.25, 10.50)` is `INCONCLUSIVE` (`+1.264%`, `CI=[-1.090%, +3.687%]`) and `desc [10.75, 11.00)` (`21.8` halos/box) **fails** `±3.0%` (`-3.407%`, `CI=[-5.908%, -0.823%]`, `d=-0.125`).

### 4. Memory Safety, Sanitizer Verification & FMA Ablation (`9eea7732`)
- **CUDA `compute-sanitizer` (CUDA 12.6, `sanitizer_summary_final.json`)**: `memcheck --leak-check full` (`0 errors`, `0 bytes leaked in 0 allocations`), `initcheck` (`0 errors`), `synccheck` (`0 errors`), `racecheck` (`0 hazards`).
- **100-Iteration Alternating Soak (`soak_100_iters_final.json`)**: `25,238` allocs == `25,238` frees (`post_cleanup_alloc_minus_free = 0`), `pool_used = pool_reserved = 0` after `p21_cuda_cleanup()`.
- **Residency & Process Hardening**:
  - `cuda_radiation.cu` / `cuda_api.h`: Validates all 9 `RadiationFieldsSetup` host arrays, hashes exact active byte ranges, holds `g_rad_mu` across lookup+upload+emplace, and explicitly documents single-simulation-per-process concurrency constraints.
  - `cuda_runtime.cu` / `cuda_mempool.cu`: `pthread_atfork` + POSIX mutex + lock-free PID/fork checks before locking `g_runtime_mu`, recording PID prior to the first `cudaGetDeviceCount` (verified on probe-only `fork()`, full-init `fork()` + `gc.collect()` + parent GPU recovery, and post-cleanup `fork()`). Recommends `spawn`; GCC `libgomp` `N_THREADS>1` post-fork deadlocks are not fixed.
- **FMA Ablation (`4bc40215`)**: `--fmad=true` changed `384^3` runtime by `0.4%` (`23.515s` vs `23.421s`), all `89/89` Phase 1–3 tests passed, and global $T_{21}$ extrema matched CPU identically.

### 5. Single-Node Multi-Thread CPU vs. CUDA Benchmarks (Pinned Node `a4`)
Measured against optimal multi-threaded CPU baselines (`N_THREADS` tuned up to 32 on 32-core Threadripper PRO 5975WX vs. 1× RTX A6000 48 GiB; direct ADACS PR #670 comparison on the same node was **BLOCKED** due to missing `meson`/`ninja`/`cmake`/`nanobind`):

| Suite | CUDA (median total) | Best CPU Baseline (median total) | Speedup vs Best CPU | Peak VRAM | Key Observation |
| --- | --- | --- | --- | --- | --- |
| `E-INTEGRAL` `192^3/64^3` | `6.862s` (`t8`) | `17.363s` (`t16`; `t1=81.98s`) | **2.53x** | `884 MiB` | `t32` CPU regresses (`31.20s`) due to memory contention |
| `E-INTEGRAL` `384^3/128^3` | `23.835s` (`t8`) | `66.524s` (`t16`; `t8=85.56s`) | **2.79x** | `3.19 GiB` | Lightcone-only speedup `3.52x` (`18.13s` vs `63.90s`) |
| `E-INTEGRAL` `768^3/256^3` (10-node LC) | `94.743s` (`t16`) | `590.890s` (`t32`) | **6.24x** | `21.13 GiB` | Lightcone **`10.98x`** (`52.57s` vs `577.41s`); IC `0.30x` (`41.71s` vs `12.52s`) due to host GSL PRNG + `3.5 GiB` H2D / `32.8 GiB` D2H |
| `L-INTEGRAL` `192^3/64^3` | `3.285s` (`t8`) | `6.373s` (`t16`) | **1.94x** | `756 MiB` | `hits=2,785`, `d2h=276 MiB` |
| `DEXM-ESF` `96^3/32^3` | `0.864s` (`t8`) | `2.778s` (`t8`) | **3.22x** | `354 MiB` | `d2h=9.1 MiB` |
| `CHMF-SAMPLER` `96^3/32^3` | `1.750s` (Philox) | `4.742s` (`t16`) | **2.71x** | `1.38 GiB` | Philox avoids `174 MiB` H2D halo transfer |
| `ACG/MCG` `192^3/64^3` (`CLASS+FLUCTS`) | `28.314s` (`cuda_t8`) | `20.346s` (`cpu_t16`; `t8=33.34s`) | `1.18x` (`t8`) / `0.72x` (`t16`) | `724 MiB` | Hybrid host CLASS/MCG steps benefit from setting `N_THREADS=16` |

---

## Proposed Staged Meson + nanobind Porting Sequence

1. **PR 1**: Shared CPU/GPU validation & anti-fallback test suite (`P21CudaStats` counters + PR #670 extrema parity) + standalone header-only `philox_rng.cuh`.
2. **PR 2**: Async CUDA memory pool (`cuda_mempool.cu`), fork-safe runtime lifecycle (`cuda_runtime.cu`), and cuFFT 32-entry LRU plan cache + GPU `filter_type == 5` (`2F3`).
3. **PR 3**: Batched multi-shell `RadiationFields` + FP64 `SpinTemperatureBox` ODE kernel + `EmissivityFields`.
4. **PR 4**: Full `IonisationBox` excursion-set + 3D EDT + `MHR00` inhomogeneous recombinations.
5. **PR 5**: Opt-in 4-method `CHMF-SAMPLER` GPU (`CUDA_FAST_HALO_SAMPLER`) + `DEXM-ESF` + `PerturbedHaloCatalog`.

---

## Known Limitations & Reviewer Checklist

- [x] Pre-existing `v4.3.2` CPU behavior preserved when CUDA is disabled or uncompiled.
- [x] Stateless Philox4x32-10 RNG bitwise-verified against Random123 KATs.
- [x] `compute-sanitizer` (`memcheck`, `initcheck`, `synccheck`, `racecheck`) and 100-iteration soak clean.
- [ ] Direct runtime benchmark comparison vs. ADACS PR #670 on the same host (blocked on `phy-gpus` by missing `meson`/`ninja`/`nanobind`; ready for maintainer run).
- [ ] Follow-up optimization targets for large boxes ($\ge 768^3$): replace full-buffer host hashing (`79 ms` f32 / `158 ms` f64 at $768^3$) with dirty-bit tracking, and generate IC noise directly on GPU (`--fast-ic-rng` opt-in or host GSL overlap) so $768^3$ ICs do not pay `3.5 GiB` H2D + `32.8 GiB` D2H round-trips.
```
