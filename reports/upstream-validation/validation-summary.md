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
| Phase 0 | Environment & Source Audit | **PASS** | [`environment.json`](environment.json), [`source-comparison.md`](source-comparison.md) |
| Phase 1 | Pre-patch 3-Config Suite (`4d0ac62`) | **PASS** | `build_cpu`: `21 passed, 86 skipped, 1 xfailed`; `cuda_off`: `107 passed, 1 xfailed`; `cuda_on`: `107 passed, 1 xfailed` |
| Phase 1 | Final Post-Patch 3-Config P0 Matrix (8 files, `--fmad=false`) | **PASS** | [`post_patch_cpu_only.xml`](regression/post_patch_cpu_only.xml) (`23 passed, 98 skipped, 1 xfailed`), [`post_patch_cuda_disabled.xml`](regression/post_patch_cuda_disabled.xml) (`121 passed, 1 xfailed`), [`post_patch_cuda_enabled.xml`](regression/post_patch_cuda_enabled.xml) (`121 passed, 1 xfailed`) |
| Phase 1 | `test_photoncons.py` Isolation (6 runs + post-patch) | **PASS** | All 6 `standalone` & `after_phase2` runs (`32 passed` on `cuda_on`) + included in all 3 `post_patch_*` runs |
| Phase 1 | PR #670 Regressions (`48/16`, `96/32`, `HII_DIM=1`) | **PASS** | 5/5 pytest [`pr670_junit.xml`](regression/pr670_junit.xml) + [`pr670_regressions.json`](regression/pr670_regressions.json) + `post_patch_cuda_*` |
| Phase 2 | `P21PhiloxRng` RNG Validation | **PASS** | [`philox_validation.json`](rng/philox_validation.json) (`overall_status: PASS`, verbatim `cuda_sampler.cu` extraction SHA256 `edd5905dfc...`) + `post_patch_cuda_enabled` |
| Phase 3 | CHMF-SAMPLER 32 / 64 / 128-seed Ensemble | **PARTIAL (HMF tail CI exceeds ±3%)** | [`summary_n128.json`](ensemble/summary_n128.json), [`raw_128seed.json`](ensemble/raw_128seed.json); globals, halos, SFRD, $\Delta^2_{21}$, and `14/18` HMF bins pass; `4/18` sparse high-mass tail HMF bins exceed $\pm 3.0\%$ 95% bootstrap CI |
| Phase 4 | Memory Safety, Residency, Fix & Post-Patch Verify | **PASS** | Fixed 2 real C/CUDA bugs + defensive guards (`cuda_radiation.cu`, `cuda_runtime.cu`); 8/8 residency tests pass pre-hardening ([`residency.log`](memory/residency.log)) & final post-hardening ([`post_patch_cuda_enabled.log`](regression/post_patch_cuda_enabled.log)) |
| Phase 4 | 100-Iteration Soak & Fingerprint Benchmark | **PASS** | [`soak_100_iters.json`](memory/soak_100_iters.json): `post_cleanup_alloc_minus_free=0`, `pool_used=0`, `pool_reserved=0`; [`fingerprint_overhead.json`](memory/fingerprint_overhead.json): `20.2–35.9 GB/s` |
| Phase 4 | CUDA `compute-sanitizer` (4 tools + post-patch memcheck) | **PASS** | [`sanitizer_summary.json`](memory/sanitizer_summary.json) (4 tools clean) + final post-patch [`sanitizer_memcheck_post_patch.log`](memory/sanitizer_memcheck_post_patch.log) (`0 errors`, `0 bytes leaked in 0 allocations`) |
| Phase 5 | Native CUDA Benchmarks (pinned `a4`, 7 suites) | **PASS** | [`native_cuda_benchmarks.json`](benchmarks/native_cuda_benchmarks.json): up to `6.24x` end-to-end (`10.98x` lightcone) speedup on `768^3/256^3` |
| Phase 5 | Upstream ADACS PR #670 Isolated Build | **BLOCKED** | [`upstream_adacs_build.log`](benchmarks/upstream_adacs_build.log): missing `meson`, `ninja`, `cmake`, `nanobind` on `phy-gpus` |
| Phase 6 | FMA Ablation (`--fmad=false` vs `--fmad=true`) | **PASS** | [`fma_ablation.json`](fma-ablation/fma_ablation.json) (`0.4%` runtime diff at $384^3$, identical extrema); `fmad=true` `89/89` Phase 1–3 tests pass |
| Phase 7 | Portability Assessment & Draft PR Docs | **PASS** | [`portability.md`](portability.md), [`issue-update.md`](issue-update.md), [`upstream-draft-pr.md`](upstream-draft-pr.md) |

> **Pre-Patch vs. Post-Patch & `NOT RUN` Scope Disclosure**:
> - **Pre-patch baseline (`4d0ac62`)**: Original Phase 1 matrix (`cpu_only_suite.log`, `cuda_disabled_suite.log`, `cuda_enabled_suite.log`), 6 `photoncons_*` isolation runs, `pr670_regressions.json`, and the reproducing pre-patch `fork()` failure (`residency_prefix_junit.xml` -> `cuda_rng.cu:508: initialization error`, `SIGKILL`).
> - **Post-`4bc4021` build (initial 2 fixes applied, prior to final 3-line defensive hardening)**: Phase 2 `philox_validation.json` (`cuda_sampler.cu` unchanged thereafter), Phase 3 128-seed ensemble (`summary_n128.json`, `raw_128seed.json`), Phase 4 100-iteration soak (`soak_100_iters.json`), 4-tool `compute-sanitizer` (`sanitizer_{memcheck,initcheck,synccheck,racecheck}.log`), Phase 5 `a4` benchmarks (`native_cuda_benchmarks.json`), and Phase 6 `--fmad=true` ablation (`fma_ablation.json`, `fmad_true_pytest.log` `89/89`).
> - **Final Post-Hardening (`build_cuda` `--fmad=false` rebuilt cleanly with `cuda_runtime.cu` `g_init_pid != -1` guard, `cuda_radiation.cu` null guards + `*_diff_host` invalidation, and post-cleanup `fork()` sub-check)**: Complete 8-file P0 matrix re-run across `post_patch_cpu_only` (`23 passed, 98 skipped, 1 xfailed`), `post_patch_cuda_disabled` (`121 passed, 1 xfailed`), and `post_patch_cuda_enabled` (`121 passed, 1 xfailed`), plus final post-patch `compute-sanitizer --tool memcheck --leak-check full` (`sanitizer_memcheck_post_patch.log`: `0 errors`, `0 bytes leaked in 0 allocations`).
> - **Explicit `BLOCKED` / `NOT RUN` Items**: (1) ADACS PR #670 cluster build (`BLOCKED`, missing `meson`/`ninja`/`cmake`/`nanobind`); (2) CUHK CHPC (`BLOCKED`, `/users/s1155206606` filesystem error); (3) Windows `amadeus` RTX 4090 (`NOT RUN`, Linux-only CFFI CUDA build); (4) Re-running the 128-seed ensemble, 100-iter soak, `initcheck`/`synccheck`/`racecheck`, `a4` benchmarks, and `--fmad=true` build after the final defensive host guards was **NOT RUN** because those guards do not touch compute kernels, RNG, or pool allocators, while the complete 8-file P0 suite and `memcheck` were re-run cleanly on the final `--fmad=false` build.

---

## 1. Phase 0: Upstream Source & Architecture Audit

Direct code inspection of `21cmfast/21cmFAST` `gpu-build-v4` (`6e749b5`) vs PR #670 (`f303ad38`) revealed substantial divergence (see [`source-comparison.md`](source-comparison.md)):
- `gpu-build-v4` (`6e749b5`) is an August 2025 Meson/nanobind snapshot lacking `InitialConditions_gpu.cu`, full `SpinTemperatureBox.cu` / `IonisationBox.cu` drivers, and multi-method `Stochasticity.cu`, and still contains debug `printf`s and global stateful `curandState` allocations in `device_rng.cu`.
- PR #670 (`f303ad38`, stacked on `release-v4.2`) adds `InitialConditions_gpu.cu` (`subsample_box_packed_kernel`), `MapMass_gpu.cu` (2LPT + static pointer cache without content hashing), `filtering.cu` (with CPU fallback for `filter_type == 5`), and `SpinTemperatureBox.cu`, using synchronous `cudaMalloc`/`cudaFree` and compile-time `#if USE_CUDA`.
- Upstream `v4.3.2` commit `b9470850` removed `tests/test_minimize_memory.py` after `SpinTemperatureBox` refactoring (retained in `IonisationBox.c` for `kinetic_temperature`), explaining why `test_minimize_memory_on_global_evolution` does not exist verbatim in `v4.3.2`.

---

## 2. Phase 1: P0 Regression Matrix, PR #670 Failures & `photoncons` Isolation

1. **Pre-Patch & Final Post-Patch Three-Configuration Matrix** (on `a4`):
   - **Pre-patch (`4d0ac62`, 5 core test files)**: `build_cpu` `21 passed, 86 skipped, 1 xfailed`; `build_cuda` (`P21_USE_CUDA=0`) `107 passed, 1 xfailed` (`363.73s`); `build_cuda` (`P21_USE_CUDA=1`) `107 passed, 1 xfailed` (`343.07s`).
   - **Final post-patch (`--fmad=false` `build_cuda` & `build_cpu`, all 8 test files including PR #670 regressions, Philox RNG, and residency)**:
     - `build_cpu` (`P21_USE_CUDA=0`): **`23 passed, 98 skipped, 1 xfailed`** in `90.04s` ([`post_patch_cpu_only.log`](regression/post_patch_cpu_only.log), [`post_patch_cpu_only.xml`](regression/post_patch_cpu_only.xml)).
     - `build_cuda` with `P21_USE_CUDA=0`: **`121 passed, 1 xfailed`** in `414.35s` ([`post_patch_cuda_disabled.log`](regression/post_patch_cuda_disabled.log), [`post_patch_cuda_disabled.xml`](regression/post_patch_cuda_disabled.xml)).
     - `build_cuda` with `P21_USE_CUDA=1`: **`121 passed, 1 xfailed`** in `395.29s` ([`post_patch_cuda_enabled.log`](regression/post_patch_cuda_enabled.log), [`post_patch_cuda_enabled.xml`](regression/post_patch_cuda_enabled.xml)).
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

Validated **production `P21PhiloxRng` directly from `src/py21cmfast/src/cuda/cuda_sampler.cu`** (distinct from `cuda_rng.cu`, which implements the 5 GSL IC PRNGs) using [`devel/validate_philox_rng.cu`](../../devel/validate_philox_rng.cu), [`devel/run_philox_validation.py`](../../devel/run_philox_validation.py), and [`tests/test_cuda_philox_rng.py`](../../tests/test_cuda_philox_rng.py). Crucially, `extract_p21_philox_struct()` extracts the **verbatim** `struct P21PhiloxRng { ... };` block directly from `cuda_sampler.cu` at test/validation time (recorded SHA256: `edd5905dfc5e0044c860f522598c625fc58bb8ff74dfdf810c4054b4623b3963` in [`philox_validation.json`](rng/philox_validation.json)), compiles that exact production header block via `nvcc`, and supplements it with end-to-end count/emit tests against the compiled production `c_21cmfast*.so` library (`halo_sampler_runs=3`), rather than maintaining an independent duplicate implementation:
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

Executed pre-registered protocol [`ensemble/protocol.md`](ensemble/protocol.md) on `a9` across `seeds = 81033..81160` ($96^3/32^3$, $L=84\text{ Mpc}$, `HALO_CATALOG_MEM_FACTOR=1.6` host buffer headroom to avoid upstream `Stochasticity.c:914` per-thread allocation overflow seen at `seed=81033` Thread 7 `282,293 > 278,213` without altering physics or RNG):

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
| HMF bins ($\ge 20$ mean halos/box) | 10 bins ($z=9.5$), 8 bins ($z=11.5$) | `14/18` bins PASS | Max `\|diff\|` `1.364%` ($z=9.5$), `1.878%` ($z=11.5$) | 4 sparse tail bins up to `[-6.82%, +4.24%]` ($z=9.5$) / `[-3.80%, +5.79%]` ($z=11.5$) | Max $|d|=0.145$ | **FAILS ±3% CI in 4/18 tail bins** |

**Statistical Unit & Explicit Failing Criteria Audit**:
- **Bootstrap Unit**: In [`devel/run_chmf_ensemble_validation.py`](../../devel/run_chmf_ensemble_validation.py) (`_paired_summary` / `_bootstrap_ci`), bootstrap confidence intervals use the **`N` independent random seeds** (`seeds = 81033..81160`, $N=32/64/128$) as the independent statistical resampling unit (10,000 resamples of per-seed paired differences `diff = gpu_vals - cpu_vals`), never individual voxels or redshift nodes.
- **Unmet Equivalence Criteria (`|rel_diff_boot95_ci| > 3.0%`)**: Across the `18` HMF bins with $\ge 20$ mean halos/box (`10` descendant bins at $z=9.5$, `8` progenitor bins at $z=11.5$), `14/18` bins in `cuda_fast_philox_vs_cpu_gsl` meet every criterion (`[8.50, 10.50)` at $z=9.5$ and `[8.50, 10.00)` at $z=11.5$, full 95% CIs within $\pm 0.08\%$ to $\pm 1.74\%$). The following **4 rare exponential-tail bins FAIL** the pre-registered $\pm 3.0\%$ 95% CI width threshold in [`summary_n128.json`](ensemble/summary_n128.json):
  - `cuda_fast_philox` $z=9.5$ `[10.50, 10.75)`: `rel_mean_diff = +0.424%`, `95% CI = [-2.320%, +3.142%]`, `$d=+0.027$`.
  - `cuda_fast_philox` $z=9.5$ `[10.75, 11.00)` (~27 halos/box): `rel_mean_diff = -1.364%`, `95% CI = [-6.822%, +4.237%]`, `$d=-0.051$`.
  - `cuda_fast_philox` $z=11.5$ `[10.00, 10.25)`: `rel_mean_diff = +1.878%`, `95% CI = [-0.262%, +4.023%]`, `$d=+0.145$`.
  - `cuda_fast_philox` $z=11.5$ `[10.25, 10.50)`: `rel_mean_diff = +0.864%`, `95% CI = [-3.804%, +5.791%]`, `$d=+0.037$`.
  - Notably, even deterministic `cuda_default` (which runs the **exact same CPU GSL halo sampler**, differing only by tiny FP rounding on the density grid flipping rare threshold halos) fails $\pm 3.0\%$ CI on `3/18` of the same tail bins: $z=9.5$ `[10.75, 11.00)` (`+1.472%`, `CI=[-0.395%, +3.339%]`) and $z=11.5$ `[10.00, 10.25)` (`+1.341%`, `CI=[-0.667%, +3.349%]`) / `[10.25, 10.50)` (`-0.893%`, `CI=[-4.782%, +2.997%]`), confirming this is intrinsic low-count Poisson sample variance ($\mathrm{SE}_\Delta \approx 2.95\%$ at $N=128$) rather than a biased Philox tail. All raw per-seed data is preserved in [`raw_128seed.json`](ensemble/raw_128seed.json).

---

## 5. Phase 4: Memory Safety, Residency Bug Fixes, Soak & Compute Sanitizer

### Two Real C/CUDA Bugs Found and Fixed
1. **fork() After Parent CUDA Initialization (`src/py21cmfast/src/cuda/cuda_runtime.cu`)**:
   - **Pre-fix reproducer**: `test_fork_after_cuda_init_behavior` crashed/deadlocked inside `[21cmFAST CUDA] cudaGetLastError() failed at cuda_rng.cu:508: initialization error` (`SIGKILL` timeout) when a child `fork()`ed after parent CUDA initialization attempted GPU execution.
   - **Root cause & fix**: Track `g_init_pid` (`getpid()`) and `g_fork_disabled`; in `is_forked_child_locked()`, `p21_cuda_ensure_init()`, `p21_cuda_is_available()`, `p21_cuda_get_stats()`, and `p21_cuda_cleanup()`, a forked child cleanly disables CUDA without invoking driver/runtime teardown on inherited handles, falling back safely to CPU. Follow-up defensive hardening sets `is_forked_child_locked()` to check `g_init_pid != (pid_t)-1 && g_init_pid != getpid()` so children forked even *after* parent `p21_cuda_cleanup()` still fall back safely (verified via an explicit post-cleanup `fork()` sub-check in `tests/test_cuda_memory_residency.py`).
   - **Operational caveat discovered**: If multi-threaded CPU OpenMP (`N_THREADS > 1`, e.g. from prior CPU fallback tests in the same process) ran in the parent before `fork()`, GCC `libgomp` itself deadlocks in the forked child on subsequent `N_THREADS > 1` parallel regions (`DeprecationWarning: This process is multi-threaded, use of fork() may lead to deadlocks in the child`). Running `N_THREADS=1` in the forked child cleanly verifies the CUDA fallback (`8/8` tests pass in `residency.log` and final `post_patch_cuda_enabled.log`); multi-threaded worker pools must use `multiprocessing` `"spawn"` (verified passing in `test_multiprocessing_spawn_workers`).
2. **Un-hashed `DeviceRadSetupCache` Key (`src/py21cmfast/src/cuda/cuda_radiation.cu`)**:
   - **Root cause & fix**: `acquire_rad_setup_cache` previously keyed `g_setup_cache` solely by pointer `m_xHII_low_box`, `num_pixels`, and `num_R` without content validation. Exported `p21_hash_host_bytes` via `cuda_common.cuh` / `cuda_mempool.cu` and stored/verified content hashes for `m_xHII_low_box`, `inverse_val_box`, `inverse_diff`, `freq_int_*_tbl`, and `freq_int_*_tbl_diff` in `DeviceRadSetupCache`, plus added in-place `freq_int_*_tbl` mutation assertions to `tests/test_cuda_memory_residency.py` and follow-up defensive hardening (`rad_setup_entry_matches` null-pointer guards and `*_diff_host` invalidation in `p21_cuda_radiation_invalidate_host_ptr`).

### Verification Summary (`tests/test_cuda_memory_residency.py`, Soak, Sanitizer, Fingerprint)
- **Residency Pytest (`8 passed in 20.81s`)**: Covers in-place host mutation, ABA pointer reuse, reused/mutated `RadiationFieldsSetup`, cosmo/astro sweeps with CPU/GPU alternation + repeated cleanup, >32 cuFFT plan cache LRU eviction across non-cubic & odd layouts, registry LRU budget eviction, simulated low-VRAM clean CPU fallback, `spawn` multiprocessing workers, and `fork`-after-init fallback.
- **100-Iteration Alternating Soak (`a2`, [`soak_100_iters.json`](memory/soak_100_iters.json))**:
  - `total_alloc_calls = 25,238`, `total_free_calls = 25,238` (**`post_cleanup_alloc_minus_free = 0`**).
  - After `p21_cuda_cleanup()` at both iteration 50 and iteration 100: `pool_used_current_bytes = 0`, `pool_reserved_current_bytes = 0`, `vram_used = 1,177.5 MiB` (0.0 MiB growth between iter 50 and 100; initial `277.5 -> 1,177.5 MiB` step reflects lazy cuFFT/CUDA context retention on first `CHMF-SAMPLER` run), `rss = 1,210.8 MiB` (`+8.71 MiB` total RSS delta from iter 0 baseline, 0.0 MiB from iter 50 to 100). Peak pool active: `2,343.5 MiB`, peak pool reserved: `2,432.0 MiB`, peak total VRAM: `3,611.5 MiB`.
- **CUDA `compute-sanitizer` (CUDA 12.6 `2024.3.0.0`, [`run_sanitizer_target.py`](../../devel/run_sanitizer_target.py))**:
  - Post-`4bc4021` 4-tool sweep (`sanitizer_{memcheck,initcheck,synccheck,racecheck}.log`): `--tool memcheck --leak-check full` (`0 errors`, `LEAK SUMMARY: 0 bytes leaked in 0 allocations`), `--tool initcheck` (`0 errors`), `--tool synccheck` (`0 errors`), `--tool racecheck` (`0 hazards displayed (0 errors, 0 warnings)`).
  - Final post-hardening `--tool memcheck --leak-check full` ([`sanitizer_memcheck_post_patch.log`](memory/sanitizer_memcheck_post_patch.log)): `SANITIZER_TARGET_OK ic=3 ion=7 sampler=3`, `0 errors`, `LEAK SUMMARY: 0 bytes leaked in 0 allocations`.
- **Fingerprint CPU Overhead ([`fingerprint_overhead.json`](memory/fingerprint_overhead.json))**:
  - Single-thread `gcc -Ofast` scan sustains `20.2–35.9 GB/s`: `0.037 ms` ($64^3$ f32), `0.79 ms` ($192^3$ f32), `2.50 ms` ($256^3$ f32), `9.23 ms` ($384^3$ f32), `22.79 ms` ($512^3$ f32), `78.99 ms` ($768^3$ f32), and `158.20 ms` ($768^3$ f64). Noticeable at $\ge 768^3$ per lookup.

---

## 6. Phase 5: Performance Benchmarks (Pinned Exclusively to Node `a4`)

All runs in [`native_cuda_benchmarks.json`](benchmarks/native_cuda_benchmarks.json) ran pinned to `-w a4` (Threadripper PRO 5975WX 32-core / RTX A6000 48 GiB) with `>= 3`–`5` warm repeats plus cold timing:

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

Measured on `a4` via [`devel/run_fma_ablation.py`](../../devel/run_fma_ablation.py) ([`fma_ablation.json`](fma-ablation/fma_ablation.json)):
- **`build_cuda_fmad_true` Pytest**: `tests/test_cuda_phase1.py`, `test_cuda_phase2.py`, `test_cuda_phase3.py` -> **`89 passed in 272.17s`** ([`fmad_true_pytest.log`](fma-ablation/fmad_true_pytest.log)).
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

**Readiness**: Ready for an **Upstream Draft PR / Component Porting Proposal** grounded in Meson/nanobind modularization (see [`portability.md`](portability.md)), with these transparent caveats documented:
1. Two newly identified C/CUDA fixes (`cuda_radiation.cu` `DeviceRadSetupCache` content hashing and `cuda_runtime.cu` post-`fork()` safe CPU fallback) are committed on `validation/upstream-v432` alongside the new validation tests and scripts; `cuda-native-v432` should cherry-pick these fixes before upstream submission.
2. Direct execution benchmarking of ADACS PR #670 could not run on `phy-gpus` due to missing `meson`/`ninja`/`nanobind` (`BLOCKED`).
3. At `DIM=768`, GPU InitialConditions (`41.7s` vs `12.5s` 32-core CPU) and full-buffer host hashing (`79 ms` f32 / `158 ms` f64) represent clear optimization targets for future PRs.
4. For `USE_MCGS=True` (`CLASS` + `FLUCTS`) mini-halo runs, setting `N_THREADS=16` rather than `8` maximizes CPU+GPU hybrid throughput (`mcg192` `cuda_t8` `28.31s` vs `cpu_t16` `20.35s`).
5. `4/18` sparse high-mass exponential-tail HMF bins exceed the pre-registered $\pm 3.0\%$ single-bin bootstrap CI width at $N=128$ (`cuda_fast_philox`: `[-2.32%, +3.14%]` / `[-6.82%, +4.24%]` at $z=9.5$, `[-0.26%, +4.02%]` / `[-3.80%, +5.79%]` at $z=11.5$; `cuda_default`: `3/18`) due to intrinsic Poisson variance while all point-estimate mean differences remain $\le 1.88\%$.
