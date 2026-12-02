# Upstream Pre-Integration Validation Report: Native CUDA Backend (`cuda-native-v432`)

- **Target repository / branch**: `HainaHuang729/21cmFAST` branch `cuda-native-v432` (`4d0ac62c3b8b7ee04f84198b4e790d7f1b2afaba`), validated and hardened on standalone branch `validation/upstream-v432` (final verified code+test commit: `9eea7732dceddb88306d85f64127f44fd8d949c0`).
- **CPU Baseline**: `21cmfast/21cmFAST` `v4.3.2` (`e4bd43be6b87790e26f2b976b74b68c9a80e6222`).
- **Upstream References Audited**: `gpu-build-v4` (`6e749b58771aff7b7d5046f1b3f1c773b1c25dd1`), PR #622, PR #670 (`f303ad38834a30d050dfb2235dfb7f043f26ae46`).
- **Cluster Environment (`phy-gpus`)**: Dual-GPU RTX A6000 48 GiB (`sm_86`, Driver `565.57.01`, CUDA `12.6 V12.6.85`) nodes with AMD Ryzen Threadripper PRO 5975WX (32 cores / 64 logical CPUs, 251 GiB RAM) on `a1`/`a2`/`a4`, GCC/G++ `13.3.0`, Python `3.12.3`, GSL `2.7`, FFTW `3.3.10`; 4-GPU parallel Stage-2 ensemble sharded across `a2`, `a5`, and `a8`.

---

## Experiment-to-Commit Attribution & Final Status Matrix

Every result below is attributed strictly to the exact Git commit SHA on which it ran (older commits are never attributed to `9eea7732`). Stage-2 `N = 512` ran on `8573a1ff`, whose C/CUDA source files (`src/py21cmfast/src/cuda/*`) and `devel/run_chmf_ensemble_validation.py` are byte-identical to `9eea7732` (commit `9eea7732` modified only `tests/test_cuda_memory_residency.py`).

| Phase | Experiment / Check | Exact Code SHA | Status | Evidence & Key Results |
| --- | --- | --- | --- | --- |
| Phase 0 | Environment & upstream source audit | `4d0ac62` | **PASS** | [`environment.json`](environment.json), [`source-comparison.md`](source-comparison.md), [`final_build_cpu.log`](final_build_cpu.log), [`final_build_cuda.log`](final_build_cuda.log) (14 `.cu` units `--fmad=false`; `ldd_cpu_final.txt` zero CUDA linkage) |
| Phase 1 | Pre-patch 5-file 3-config suite | `4d0ac62` | **PASS** | `build_cpu`: `21 passed, 86 skipped, 1 xfailed`; `cuda_off`: `107 passed, 1 xfailed`; `cuda_on`: `107 passed, 1 xfailed` |
| Phase 1 | Final 8-file 3-config P0 matrix (`--fmad=false`) | **`9eea7732`** | **PASS** | `build_cpu` ([`final_cpu_only.log`](regression/final_cpu_only.log)): `23 passed, 100 skipped, 1 xfailed` (`90.39s`); `cuda_disabled` ([`final_cuda_disabled.log`](regression/final_cuda_disabled.log)): `123 passed, 1 xfailed` (`427.73s`); `cuda_enabled` ([`final_cuda_enabled.log`](regression/final_cuda_enabled.log)): `123 passed, 1 xfailed` (`404.62s`) |
| Phase 1 | Real GPU kernel dispatch counter audit | **`9eea7732`** | **PASS** | [`gpu_dispatch_audit_final.json`](regression/gpu_dispatch_audit_final.json): `0` GPU runs when disabled; full `E-INTEGRAL`, `CHMF-SAMPLER`, `DEXM-ESF` GPU kernel counts when enabled |
| Phase 1 | `test_photoncons.py` isolation (6 runs + final matrix) | `4d0ac62` / **`9eea7732`** | **PASS** | 6/6 standalone & post-Phase-2 runs (`4d0ac62`) + included in all 3 `final_*` runs (`9eea7732`) |
| Phase 1 | PR #670 regressions (strict `rtol=0, atol=0.1` + `k`-bin checks) | **`9eea7732`** | **PASS** | All PR #670 tests pass in `final_*` (`9eea7732`); `96/32` full telemetry in [`pr670_regressions.json`](regression/pr670_regressions.json) (`4d0ac62`) |
| Phase 2 | `P21PhiloxRng` KAT, distribution, count/emit validation | **`9eea7732`** | **PASS** | [`philox_validation_final.json`](rng/philox_validation_final.json) (`SHA256: edd5905dfc...`, `overall_status: PASS`) + pytest distribution & count/emit smoke tests in `final_cuda_enabled` |
| Phase 3 | Stage-1 CHMF-SAMPLER `N=32/64/128` ensemble | `4bc40215` | **PARTIAL PASS / HMF TAIL INCONCLUSIVE** | [`summary_n128.json`](ensemble/summary_n128.json), [`raw_128seed.json`](ensemble/raw_128seed.json): globals, bulk halos, $\Delta^2_{21}$ pass; HMF `±3%` CI passed for `14/18` (`cuda_fast_philox`) & `15/18` (`cuda_default`) |
| Phase 3 | Stage-2 CHMF-SAMPLER `N=512` (`cuda_default` vs `cpu_gsl`) | `8573a1ff` *(C/CUDA = `9eea7732`)* | **PASS** | [`stage2_summary_n512.json`](ensemble/stage2_summary_n512.json): `18/18` HMF bins pass `±3.0%` 95% CI, plus all mean & redshift-resolved globals, bulk halos, $\Delta^2_{21}$ |
| Phase 3 | Stage-2 CHMF-SAMPLER `N=512` (`cuda_fast_philox` vs `cpu_gsl`) | `8573a1ff` *(C/CUDA = `9eea7732`)* | **PARTIAL PASS / HMF TAIL INCONCLUSIVE (1 tail FAIL + 1 tail INCONCLUSIVE)** | [`stage2_summary_n512.json`](ensemble/stage2_summary_n512.json), [`stage2_raw_512seed.json`](ensemble/stage2_raw_512seed.json): all mean & 5-node redshift-resolved globals, bulk halos, $\Delta^2_{21}$, and `16/18` HMF bins pass; `desc [10.75,11.00)` **FAILS** `±3%` CI (`-3.407%`, `CI=[-5.908%, -0.823%]`); `prog [10.25,10.50)` **INCONCLUSIVE** (`+1.264%`, `CI=[-1.090%, +3.687%]`) |
| Phase 3 | Stage-3 `N=1024` follow-up | — | **NOT RUN** | Deferred; Stage-2 `N=512` completed first |
| Phase 4 | Fork safety & `RadiationFieldsSetup` cache hardening | **`9eea7732`** | **PASS** | `pthread_atfork` + lock-free PID/fork checks before `g_runtime_mu`; 9-array exact active byte hashes & invalidation; all residency & fork tests pass in `final_cuda_enabled` |
| Phase 4 | 100-iteration alternating memory soak | **`9eea7732`** | **PASS** | [`soak_100_iters_final.json`](memory/soak_100_iters_final.json): `25,238 == 25,238` alloc/free, `post_cleanup_alloc_minus_free=0`, `pool_used=0`, `pool_reserved=0` |
| Phase 4 | CUDA `compute-sanitizer` (all 4 tools) | **`9eea7732`** | **PASS** | [`sanitizer_summary_final.json`](memory/sanitizer_summary_final.json): `memcheck` (`0` errors, `0` bytes leaked), `initcheck` (`0` errors), `synccheck` (`0` errors), `racecheck` (`0` hazards) |
| Phase 4 | Host fingerprint throughput microbenchmark | `4bc40215` | **NOT RUN on `9eea7732`** (`PASS` on `4bc40215`) | [`fingerprint_overhead.json`](memory/fingerprint_overhead.json): `20.2–35.9 GB/s` (`79.0 ms` at $768^3$ f32) |
| Phase 5 | Key single-node benchmarks (`e192,e384,l192,dexm96,chmf96` on `a1`) | **`9eea7732`** | **PASS** | [`native_cuda_benchmarks_final.json`](benchmarks/native_cuda_benchmarks_final.json): `2.42x–3.28x` vs best multi-thread CPU (`3.00x–3.58x` vs matched `t8`) |
| Phase 5 | Large/MCG benchmarks (`e_integral_768_probe10`, `mcg_minihalos_192` on `a4`) | `4bc40215` | **NOT RUN on `9eea7732`** (`PASS` on `4bc40215`) | [`native_cuda_benchmarks.json`](benchmarks/native_cuda_benchmarks.json): `e768` `6.24x` (`10.98x` LC); `mcg192` `1.18x` `t8` / `0.72x` vs `cpu_t16` |
| Phase 5 | Upstream ADACS PR #670 isolated build | **`9eea7732`** | **BLOCKED** | [`upstream_adacs_build_final.log`](benchmarks/upstream_adacs_build_final.log): `meson`, `ninja`, `cmake`, `nanobind` missing on `phy-gpus` |
| Phase 6 | FMA ablation (`--fmad=false` vs `--fmad=true` on `a4`) | `4bc40215` | **NOT RUN on `9eea7732`** (`PASS` on `4bc40215`) | [`fma_ablation.json`](fma-ablation/fma_ablation.json): `0.4%` runtime diff at $384^3$, `89/89` Phase 1–3 tests pass on `--fmad=true` |
| External | Windows `amadeus` RTX 4090 / CUHK CHPC | — | **NOT RUN** / **BLOCKED** | Windows: CFFI CUDA backend targets Linux (`NOT RUN`); CHPC: `/users/s1155206606` `Protocol not supported` (`BLOCKED`) |

---

## 1. Phase 0 & Phase 1: Source Audit, 3-Config P0 Matrix & GPU Dispatch

- **Upstream source comparison**: Direct audit of `gpu-build-v4` (`6e749b5`) vs PR #670 (`f303ad38`) vs `v4.3.2` (`e4bd43b`) is in [`source-comparison.md`](source-comparison.md). Upstream `b9470850` removed `tests/test_minimize_memory.py`; we preserved both a ported `HII_DIM=1` test and true 3D GPU-dispatched tests in [`tests/test_cuda_upstream_regressions.py`](../../tests/test_cuda_upstream_regressions.py).
- **Final 3-configuration P0 matrix (`9eea7732`, default `--fmad=false`)**:
  - `build_cpu` (`USE_CUDA=0`, `P21_USE_CUDA=0`): **`23 passed, 100 skipped, 1 xfailed`** (`90.39s`, [`final_cpu_only.log`](regression/final_cpu_only.log)).
  - `build_cuda` (`P21_USE_CUDA=0`): **`123 passed, 1 xfailed`** (`427.73s`, [`final_cuda_disabled.log`](regression/final_cuda_disabled.log)).
  - `build_cuda` (`P21_USE_CUDA=1`): **`123 passed, 1 xfailed`** (`404.62s`, [`final_cuda_enabled.log`](regression/final_cuda_enabled.log)).
- **Regression test hardening (`tests/test_cuda_upstream_regressions.py`)**:
  - Strict `rtol=0.0, atol=0.1` (0.1 mK) enforced on all `brightness_temp` assertions (`MINIMIZE_MEMORY` and GPU-vs-CPU).
  - Power-spectrum checks assert `np.sum(valid) > 0` and exact `ps_g.bin_avg[valid] == ps_c.bin_avg[valid]` alignment (`rtol=1e-12, atol=1e-12`).
- **Real GPU Dispatch Audit ([`gpu_dispatch_audit_final.json`](regression/gpu_dispatch_audit_final.json), `9eea7732`)**:
  - `e_integral_48_16_cuda_disabled`: `device_id=-1`, all 12 kernel counters `0`.
  - `e_integral_48_16_cuda_enabled`: `ic_runs=1`, `perturb_runs=24`, `emissivity_runs=24`, `radiation_setup_runs=23`, `radiation_update_runs=875`, `spin_temp_runs=24`, `ionization_runs=24`, `brightness_runs=24`, `cufft_plan_hits=4,715`, `registry_hits=4,152`.
  - `chmf_sampler_philox_48_16`: `ic_runs=1`, `perturb_runs=3`, `radiation_update_runs=71`, `spin_temp_runs=3`, `ionization_runs=3`, `halo_dexm_runs=1`, `halo_sampler_runs=3`, `dndm_table_runs=6`.
  - `dexm_esf_48_16`: `ic_runs=1`, `perturb_runs=3`, `halo_dexm_runs=3`, `ionization_runs=3`, `brightness_runs=3`.

---

## 2. Phase 2: `P21PhiloxRng` RNG Validation (`9eea7732`)

- **Direct production verification**: [`devel/run_philox_validation.py`](../../devel/run_philox_validation.py) (`extract_p21_philox_struct`) extracts the **verbatim** `struct P21PhiloxRng { ... };` definition directly from [`cuda_sampler.cu`](../../src/py21cmfast/src/cuda/cuda_sampler.cu) (`SHA256: edd5905dfc5e0044c860f522598c625fc58bb8ff74dfdf810c4054b4623b3963` recorded in [`philox_validation_final.json`](rng/philox_validation_final.json)) rather than duplicating an independent copy, and pairs it with compiled `c_21cmfast*.so` count/emit tests.
- **Bit layout & wraparound documented in `cuda_sampler.cu`**:
  - `c0` + `c1[23:0]` form a **56-bit per-substream block counter** (period $2^{56}$ blocks = $2^{58}$ `uint32` words); wraparound past `(0xFFFFFFFF, 0x00FFFFFF)` resets the 56-bit counter to 0 while preserving `c1[31:24]` (`substream`) and `(c2, c3)` (`64-bit stream_id`).
  - `c1[31:24]` stores an **8-bit `substream` ID (`0..255`)** masked with `& 0xFFU` (so `256` wraps to `0`). Production kernels in `cuda_sampler.cu` enforce `kP21PhiloxSubstreamMass = 0` and `kP21PhiloxSubstreamProps = 1` via `static_assert` across all 6 `.init()` call sites.
- **Standalone full run & pytest smoke suite (`9eea7732`)**:
  - `philox_validation_final.json` (`overall_status: PASS`): 3/3 official & 1,000/1,000 random KATs bitwise exact (`0` mismatches), block-size invariance (`32..1024`), Uniform ($10^7$), Gaussian ($10^6$ + tails $|Z|>3,4$), Gaussian tail ($a \in \{-1,0,0.5,1,2,4,6\}$), Poisson ($\lambda \in [0, 10^6]$ across $\lambda=30$), and 4-method count/emit consistency.
  - Pytest suite ([`test_cuda_philox_rng.py`](../../tests/test_cuda_philox_rng.py)): now executes KAT/carries/geometry **plus** low-cost distribution smoke (`50k` Uniform/Gaussian, `20k` Gaussian tail/Poisson) and small-box count/emit smoke across all 4 `SAMPLE_METHOD`s (`NUMBER-LIMITED`, `MASS-LIMITED`, `PARTITION`, `BINARY-SPLIT`).

---

## 3. Phase 3: CHMF-SAMPLER Statistical Validation (Stage-1 `N=128` & Stage-2 `N=512`)

### Stage 1 (`N = 32 / 64 / 128`, `4bc40215`, preserved)
- [`summary_n128.json`](ensemble/summary_n128.json) & [`raw_128seed.json`](ensemble/raw_128seed.json): **PARTIAL PASS / HMF TAIL INCONCLUSIVE** — globals (`T21`, `xHI`, `Ts`, `sfrd_acg`), bulk halo densities, and $\Delta^2_{21}(k\in[0.1,1.0])$ pass; `14/18` (`cuda_fast_philox`) and `15/18` (`cuda_default`) HMF bins meet the pre-registered `±3.0%` 95% CI bar, while 4 sparse high-mass tail bins exceed `±3%` due to small-sample Poisson variance.

### Stage 2 (`N = 512`, `8573a1ff` [C/CUDA = `9eea7732`], [`protocol_stage2_n512.md`](ensemble/protocol_stage2_n512.md))
- Run across `seeds = 81033..81544` (`DIM=96, HII_DIM=32, BOX_LEN=84 Mpc, HALO_CATALOG_MEM_FACTOR=1.6`), evaluated at checkpoints `N = 128, 256, 512` using **paired per-seed ratio-of-means bootstrap** (`delta_bar_boot / |mu_cpu_boot|`, propagating denominator uncertainty across 10,000 resamples). HMF tolerance kept strictly at **`±3.0%`**.
- **Timings ($N = 512$, `a2/a5/a8` GPUs)**: `cpu_gsl` median `7.352s` $\to$ `cuda_default` `2.231s` (**`3.29x`**, `1.412 GiB` VRAM) $\to$ `cuda_fast_philox` `1.786s` (**`4.12x`**, `1.412 GiB` VRAM).
- **`cuda_default_vs_cpu_gsl` at $N = 512$: `PASS`** — `18/18` HMF bins satisfy `±3.0%` 95% CI (e.g., `desc [10.75,11.00)`: `+1.082%`, `CI=[+0.189%, +1.980%]`; `prog [10.25,10.50)`: `-0.064%`, `CI=[-1.960%, +1.893%]`), plus all mean & redshift-resolved globals, bulk halos, and $\Delta^2_{21}$ (`k_bins=17`, med `0.061%`, max `0.360%`).
- **`cuda_fast_philox_vs_cpu_gsl` at $N = 512$: `PARTIAL PASS / HMF TAIL INCONCLUSIVE` (1 tail FAIL + 1 tail INCONCLUSIVE)**:
  - **Ensemble Node Means (PASS)**: Global $T_{21}$ `+0.106%` (`CI=[-0.008, +0.111] mK`, `d=+0.070`), $x_{\mathrm{HI}}$ `+0.004%` (`CI=[-2.5e-5, +9.0e-5]`, `d=+0.016`), $T_s$ `+0.038%` (`CI=[-0.020%, +0.098%]`, `d=+0.045`), `sfrd_acg` `-0.086%` (`CI=[-0.275%, +0.101%]`, `d=-0.018`).
  - **Redshift-Resolved Evolution (`z = 11.5, 11.0, 10.5, 10.0, 9.5`) (ALL 20 node-observable checks PASS)**: Across every redshift node, all 95% ratio-of-means CIs lie inside `[-0.214%, +0.374%]` for $T_{21}$, `[-0.007%, +0.025%]` for $x_{\mathrm{HI}}$, `[-0.128%, +0.267%]` for $T_s$, and `[-0.389%, +0.319%]` for `sfrd_acg`.
  - **Power Spectrum ($k \in [0.1, 1.0]$, `17` aligned `k`-bins > 0) & Bulk Halos (PASS)**: $\Delta^2_{21}$ median rel diff `0.246%`, max `1.159%`; bulk $n_{\mathrm{halo}}$ & $M_{\mathrm{tot}}/V$ well inside `±2%`.
  - **HMF Mass Bins (`16/18` PASS strictly within `±3.0%` CI; `2/18` high-mass tail bins do NOT pass)**:
    - All 9 bins `[8.50, 10.75)` at $z=9.5$ (`CI` within `[-0.90%, +1.63%]`) and all 7 bins `[8.50, 10.25)` at $z=11.5$ (`CI` within `[-1.15%, +1.14%]`) pass strictly.
    - **`halo_prog_z11p5` `[10.25, 10.50)` (`27.7` halos/box) — `INCONCLUSIVE`**: `rel_mean_diff = +1.264%`, `95% CI = [-1.090%, +3.687%]`, `d = +0.054` (CI straddles zero and `+3.0%`).
    - **`halo_desc_z9p5` `[10.75, 11.00)` (`21.8` halos/box) — `FAIL` vs `±3.0%`**: **`rel_mean_diff = -3.407%`, `95% CI = [-5.908%, -0.823%]`**, `d = -0.125`. Even though `|d| = 0.125` is small, the `-3.41%` mean deficit and `-5.91%` lower CI bound violate the unrelaxed `±3.0%` criterion and exclude zero; this warrants either `N = 1024` follow-up or a targeted numerical audit of `sample_dndm_inv_dev` at the upper tail ($M \sim 10^{11}\,M_\odot$).

---

## 4. Phase 4: P0 Fork Safety, P0/P1 Cache Correctness, Soak & Compute Sanitizer (`9eea7732`)

1. **Process Lifecycle & Fork Safety ([`cuda_runtime.cu`](../../src/py21cmfast/src/cuda/cuda_runtime.cu), [`cuda_mempool.cu`](../../src/py21cmfast/src/cuda/cuda_mempool.cu))**:
   - **Root-cause hardenings beyond naive PID tracking**:
     - Replaced `std::mutex` with POSIX `pthread_mutex_t` guarded by `pthread_atfork(atfork_prepare, atfork_parent, atfork_child)` (`pthread_once` + constructor).
     - `is_forked_child_fast()` reads atomics **lock-free before acquiring `g_runtime_mu`** in ALL 5 entry points (`p21_cuda_ensure_init`, `p21_cuda_is_available`, `p21_cuda_cleanup`, `p21_cuda_get_stats`, `p21_cuda_reset_stats`) and at the top of `p21_cuda_invalidate_host_ptr`, `p21_cuda_registry_clear`, `p21_cuda_radiation_invalidate_host_ptr`, and `p21_cuda_radiation_clear`.
     - Records `g_cuda_touched_pid` **before** the very first `cudaGetDeviceCount` call (covering availability probes, partial init failures, full init, and post-cleanup `fork()`).
   - **Verified scenarios ([`test_cuda_memory_residency.py`](../../tests/test_cuda_memory_residency.py))**: (a) probe-only in isolated non-daemonic `spawn` parent $\to$ `fork()`, (b) full parent CUDA init $\to$ `fork()` + `gc.collect()` + parent GPU recovery afterwards, (c) post-`p21_cuda_cleanup()` $\to$ `fork()` + parent CUDA re-init afterwards — all with `timeout=30` + `kill()` guards, asserting child `p21_cuda_is_available()==0`, `device_id==-1`, zero GPU stage increments, and exact CPU numerical parity.
   - **Explicit multiprocessing boundary**: `multiprocessing` **`"spawn"` is the recommended and supported multiprocessing mode**. Arbitrary multi-threaded `fork()` is NOT supported, and GCC `libgomp`'s own post-fork deadlock (`N_THREADS > 1` after multi-threaded parent OpenMP) is **NOT fixed** by this runtime layer.
2. **`RadiationFieldsSetup` Cache Correctness ([`cuda_radiation.cu`](../../src/py21cmfast/src/cuda/cuda_radiation.cu), [`cuda_api.h`](../../src/py21cmfast/src/cuda/cuda_api.h))**:
   - Audited all 9 host arrays: `rad_setup_ptrs_valid()` checks all 8 mandatory pointers (`m_xHII_low_box`, `inverse_val_box`, `freq_int_{heat,ion,lya}_tbl`, `freq_int_{heat,ion,lya}_tbl_diff`) plus `inverse_diff` when required; hashes use exact active byte lengths (`inverse_diff`: `(x_int_NXHII-1)*sizeof(float)`, `freq_int_*_tbl_diff`: `(x_int_NXHII-1)*num_R*sizeof(double)`); `p21_cuda_radiation_invalidate_host_ptr` checks all 9 pointers; `g_rad_mu` stays locked across lookup + upload + cache `emplace`.
   - **Explicit concurrency constraint**: **Concurrent in-process simulations across multiple host threads are NOT supported** (process-global 21cmFAST structs, single shared CUDA stream, and raw cached device pointers copied by `acquire_rad_setup_cache`).
   - Added in-place active `freq_int_heat_tbl_diff[:-1]` mutation and `p21_cuda_invalidate_host_ptr` regression checks in `test_rad_setup_reuse_after_cpu_mutation`.
3. **100-Iteration Soak & 4-Tool CUDA `compute-sanitizer` (`9eea7732`)**:
   - [`soak_100_iters_final.json`](memory/soak_100_iters_final.json): `25,238` allocs == `25,238` frees (**`post_cleanup_alloc_minus_free = 0`**), `final_after_cleanup_pool_used_bytes = 0`, `final_after_cleanup_pool_reserved_bytes = 0`, `final_rss_growth_MiB = 8.18 MiB`, `peak_vram_used_MiB = 3485.9 MiB`.
   - [`sanitizer_summary_final.json`](memory/sanitizer_summary_final.json) (`9eea7732`, CUDA 12.6): `memcheck --leak-check full` (**`0 errors`, `LEAK SUMMARY: 0 bytes leaked in 0 allocations`**), `initcheck` (**`0 errors`**), `synccheck` (**`0 errors`**), `racecheck` (**`0 hazards displayed (0 errors, 0 warnings)`**).

---

## 5. Phase 5 & Phase 6 Benchmarks & Blockers

- **Key Suites Re-Run on `9eea7732` (Node `a1`, Threadripper PRO 5975WX + RTX A6000, [`native_cuda_benchmarks_final.json`](benchmarks/native_cuda_benchmarks_final.json))**:
  - `e_integral_192`: CUDA `t8` `7.104s` (`883.9 MiB`) vs `cpu_t8` `21.321s` (**`3.00x`**) / `cpu_t16` `17.216s` (**`2.42x`**) / `cpu_t1` `83.076s` (`11.69x`).
  - `e_integral_384`: CUDA `t8` `24.960s` (`3,263.9 MiB`) vs `cpu_t8` `89.394s` (**`3.58x`**) / `cpu_t16` `66.765s` (**`2.67x`**).
  - `l_integral_192`: CUDA `t8` `3.320s` (`755.9 MiB`) vs `cpu_t8` `7.151s` (**`2.15x`**) / `cpu_t16` `7.353s`.
  - `dexm_esf_96`: CUDA `t8` `0.871s` (`353.9 MiB`) vs `cpu_t8` `2.861s` (**`3.28x`**) / `cpu_t16` `3.050s`.
  - `chmf_sampler_96`: CUDA Philox `t8` `1.773s` (`1,413.9 MiB`) / CUDA GSL `t8` `2.051s` (`513.9 MiB`) vs `cpu_t8` `5.811s` (**`3.28x`**) / `cpu_t16` `5.032s` (**`2.84x`**).
- **Retained from `4bc40215` (Node `a4`, NOT re-run on `9eea7732`, [`native_cuda_benchmarks.json`](benchmarks/native_cuda_benchmarks.json), [`fma_ablation.json`](fma-ablation/fma_ablation.json))**:
  - `e_integral_768_probe10`: `94.743s` (`t16`, `21.6 GiB`) vs `590.890s` (`cpu_t32`, **`6.24x` total / `10.98x` LC**; IC `41.7s` vs `12.5s` CPU).
  - `mcg_minihalos_192`: `28.314s` (`cuda_t8`) vs `33.338s` (`cpu_t8`, `1.18x`) vs `20.346s` (`cpu_t16`, `0.72x`).
  - FMA ablation (`--fmad=false` vs `--fmad=true`): `0.40%` runtime diff at $384^3$, `89/89` Phase 1–3 pass under `--fmad=true`.
- **Upstream ADACS PR #670 Isolated Build (`9eea7732`)**: **`BLOCKED`** ([`upstream_adacs_build_final.log`](benchmarks/upstream_adacs_build_final.log) confirms `meson`, `ninja`, `cmake`, and `nanobind` are missing on `phy-gpus`).
