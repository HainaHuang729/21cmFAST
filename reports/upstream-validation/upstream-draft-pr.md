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

### 1. Functional Regressions & Historical PR #670 Scenarios
- **Final Post-Hardening 3-Config P0 Matrix** (`test_global_evolution.py`, `test_cuda_phase{1,2,3}.py`, `test_photoncons.py`, `test_cuda_upstream_regressions.py`, `test_cuda_philox_rng.py`, `test_cuda_memory_residency.py`):
  - CPU-only build (`USE_CUDA=0`, `P21_USE_CUDA=0`): `23 passed, 98 skipped, 1 xfailed` (`90.04s`; pre-patch 5-file baseline `21 passed, 86 skipped, 1 xfailed`).
  - CUDA build (`--fmad=false`) with GPU disabled (`P21_USE_CUDA=0`): `121 passed, 1 xfailed` (`414.35s`; pre-patch 5-file baseline `107 passed, 1 xfailed`).
  - CUDA build (`--fmad=false`) with GPU enabled (`P21_USE_CUDA=1`): `121 passed, 1 xfailed` (`395.29s`; pre-patch 5-file baseline `107 passed, 1 xfailed`; `--fmad=true` Phase 1–3 passed `89/89`).
- **`test_photoncons.py` Isolation**: All 6 standalone and post-Phase-2 runs across `cpu_only`, `cuda_off`, and `cuda_on` exited cleanly (`32/32` combined on `cuda_on`).
- **PR #670 Failure Scenarios** (`tests/test_cuda_upstream_regressions.py` 5/5 passed; `devel/run_pr670_regressions.py`):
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

### 3. Expanded `CHMF-SAMPLER` Statistical Ensemble (32 / 64 / 128 Seeds)
Fixed `96^3 / 32^3`, $L=84\text{ Mpc}$, `seeds = 81033..81160` (`HALO_CATALOG_MEM_FACTOR=1.6` host buffer headroom to avoid upstream `Stochasticity.c:914` per-thread allocation overflow seen at `seed=81033` Thread 7 without changing physics/RNG):

- **Median Compute Time ($N=128$)**: `8.628s` (`cpu_gsl`) $\to$ `2.320s` (`cuda_default`, **3.72x**) $\to$ `1.813s` (`cuda_fast_philox`, **4.76x**, `2.47 GiB` peak VRAM).
- **`cuda_fast_philox` vs `cpu_gsl` at $N=128$ (10,000 bootstrap resamples)**:
  - Global $T_{21}$: `95% CI = [-0.058, +0.172] mK` (`|d|=0.081`); $x_{\mathrm{HI}}$: `[-0.00011, +0.00013]` (`|d|=0.006`); $T_s$: `[-0.12%, +0.12%]` (`|d|=0.005`); `sfrd_acg`: `[-0.52%, +0.22%]`; $n_{\mathrm{halo}}$ & $M_{\mathrm{tot}}/V$: max `|CI| <= 0.092%`; $\Delta^2_{21}(k \in [0.1, 1.0])$ median rel diff `0.411%` (max `2.242%`). All meet our pre-registered thresholds (`ensemble/protocol.md`).
  - HMF bins ($\ge 20$ mean halos/box): `14/18` bins meet $\pm 3.0\%$ 95% bootstrap CI; `4` sparse high-mass exponential-tail bins fail the $\pm 3.0\%$ CI width criterion in `cuda_fast_philox` (`z=9.5` `[10.50,10.75)` `[-2.32%,+3.14%]` & `[10.75,11.00)` `[-6.82%,+4.24%]`; `z=11.5` `[10.00,10.25)` `[-0.26%,+4.02%]` & `[10.25,10.50)` `[-3.80%,+5.79%]`) as do `3/18` in deterministic `cuda_default` due to Poisson sample variance at low halo counts (~27 halos/box), while all point-estimate mean differences remain $\le 1.88\%$ (`d <= 0.145`).

### 4. Memory Safety, Sanitizer Verification & FMA Ablation
- **CUDA `compute-sanitizer` (CUDA 12.6)**: 4-tool sweep (`memcheck --leak-check full`, `initcheck`, `synccheck`, `racecheck`) clean (`0 errors`, `0 bytes leaked`, `0 hazards`), and final post-hardening `memcheck --leak-check full` re-verified `0 errors` and `0 bytes leaked in 0 allocations`.
- **100-Iteration Alternating Soak**: `25,238` allocs == `25,238` frees (`post_cleanup_alloc_minus_free = 0`), `pool_used = pool_reserved = 0` after `p21_cuda_cleanup()`, `0.0 MiB` VRAM/RSS drift between iterations 50 and 100.
- **Residency & Hardening Fixes Included**:
  - `cuda_radiation.cu`: Added full content-hash checks (`p21_hash_host_bytes`) to `DeviceRadSetupCache` to catch in-place host mutations of reused `RadiationFieldsSetup` structs.
  - `cuda_runtime.cu`: Added `g_init_pid` / `g_fork_disabled` so child processes `fork()`ed after parent CUDA init safely fall back to CPU without touching inherited CUDA driver handles (`test_cuda_memory_residency.py` `8/8` passed; multi-threaded `N_THREADS>1` pools should use `spawn` to avoid GCC `libgomp` post-fork deadlocks).
- **FMA Ablation (`--fmad=false` vs `--fmad=true`)**: `384^3` runtime differed by `0.4%` (`23.515s` vs `23.421s`), all `89/89` Phase 1–3 tests passed under `--fmad=true`, and global $T_{21}$ extrema matched CPU identically in both builds.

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
