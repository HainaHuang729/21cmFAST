# Progress Update for Issue #1: Comprehensive Upstream Pre-Integration Validation

Completed end-to-end validation of `cuda-native-v432` (`4d0ac62`) against `v4.3.2` (`e4bd43b`) and upstream `gpu-build-v4` (`6e749b5`) / PR #622 / PR #670 (`f303ad38`) on `phy-gpus` (RTX A6000 48 GiB `sm_86`, CUDA `12.6`, GCC `13.3.0`, Threadripper PRO 5975WX). All artifacts live under `reports/upstream-validation/` on branch `validation/upstream-v432`.

## Key Results

1. **P0 Regressions & PR #670 Historical Failures (`PASS`)**:
   - **3-config test matrix** (`test_global_evolution.py`, `test_cuda_phase{1,2,3}.py`, `test_photoncons.py`): CPU-only build `21 passed, 86 skipped, 1 xfailed`; CUDA build w/ GPU disabled `107 passed, 1 xfailed`; CUDA build w/ GPU enabled `107 passed, 1 xfailed` (pre-patch; post-patch `test_cuda_phase2.py` `27/27` passed on `--fmad=false` and `89/89` Phase 1–3 tests passed on `--fmad=true`).
   - **`test_photoncons.py` isolation**: All 6 standalone and post-Phase-2 runs passed (`0` failures; `32/32` combined on `cuda_on`).
   - **PR #670 scenarios**: Ported `v4.2` `test_minimize_memory_on_global_evolution` (`L-INTEGRAL`, `E-INTEGRAL`) passed (`0.0 mK` diff; `HII_DIM=1` falls back to CPU by design). True 3D GPU-dispatched `48/16` & `96/32` checks passed (`5/5` in `test_cuda_upstream_regressions.py`): at `96/32`, `lowres_density_corr = 0.9999999999999761`, global $T_{21}$ extrema matched **exactly** for both `E-INTEGRAL` (`max_abs = 0.00155 mK`) and `CONST-ION-EFF` (`max_abs = 0.00254 mK`), voxel $T_{21}$ rel RMS `<= 2.55e-5`, and `MINIMIZE_MEMORY` True vs False delta `= 0.0 mK`.

2. **Philox4x32-10 RNG (`P21PhiloxRng` in `cuda_sampler.cu`) (`PASS`)**:
   - **3/3 official Random123 KATs** and **1,000 randomized KATs** matched bitwise (`0` mismatches).
   - Bitwise invariant across launch geometries (`32..1024`), clean 56-bit counter carry & wraparound preserving 8-bit `substream` (`0..255`; `256` wraps to `0`) and 64-bit `stream_id`.
   - Passed Uniform ($10^7$), Gaussian + extreme tail ($a \in [0, 6]$), and Poisson ($\lambda \in [0, 10^6]$ across Knuth/PTRS threshold $\lambda=30$) tests plus all 4 count/emit halo sampler methods.

3. **CHMF-SAMPLER Ensemble (`N = 32 / 64 / 128` seeds) (`PASS`, HMF tail CI caveat noted)**:
   - At $N=128$ ($96^3/32^3$, `HALO_CATALOG_MEM_FACTOR=1.6`): `cuda_fast_philox` achieved **`4.76x` median speedup** (`1.813s` vs `8.628s` CPU GSL) and `cuda_default` **`3.72x`** (`2.320s`) within `2.47 GiB` VRAM.
   - Global $T_{21}$ (`95% CI [-0.058, +0.172] mK`, $|d|=0.081$), $x_{\mathrm{HI}}$ (`[-0.00011, +0.00013]`), $T_s$ (`[-0.12%, +0.12%]`), `sfrd_acg` (`[-0.52%, +0.22%]`), $n_{\mathrm{halo}}$ & $M_{\mathrm{tot}}/V$ (`max |CI| <= 0.092%`), and $\Delta^2_{21}(k \in [0.1, 1.0])$ (`med 0.41%`, `max 2.24%`) all met pre-registered `protocol.md` criteria. Sparse high-mass HMF tail bins (`~27 halos/box`) had mean diffs `<= 1.88%` with Poisson CIs up to `±6.82%`.

4. **Memory Safety, Bug Fixes & Compute Sanitizer (`PASS`)**:
   - **Found & fixed 2 real C/CUDA bugs**:
     1. `cuda_runtime.cu`: A child `fork()`ed after parent CUDA initialization hit `cuda_rng.cu:508: initialization error` and deadlocked. Added `g_init_pid` / `g_fork_disabled` so forked children cleanly disable CUDA and fall back to CPU (note: `N_THREADS > 1` OpenMP after multi-threaded parent calls still deadlocks GCC `libgomp`, so `spawn` is required for multi-threaded pools).
     2. `cuda_radiation.cu`: `DeviceRadSetupCache` keyed only by pointer `m_xHII_low_box` without content validation. Exported `p21_hash_host_bytes` and added full buffer/table hashing for `RadiationFieldsSetup`.
   - `test_cuda_memory_residency.py`: **8/8 passed** (with `N_THREADS=1` in the `fork` child test).
   - **100-iter soak** (`a2`): `25,238` allocs == `25,238` frees (`post_cleanup_alloc_minus_free = 0`), `pool_used = 0`, `pool_reserved = 0`, `0.0 MiB` VRAM/RSS drift from iter 50 to 100 after cleanup.
   - **CUDA `compute-sanitizer`**: `0` errors in `memcheck --leak-check full` (`0 bytes leaked`), `initcheck`, `synccheck`, and `racecheck` (`0 hazards`).

5. **Pinned `a4` Benchmarks, FMA Ablation & ADACS Build**:
   - `e_integral_192`: `6.862s` CUDA vs `17.363s` best CPU `t16` (**2.53x**; vs `81.98s` `t1` = 11.95x).
   - `e_integral_384`: `23.835s` CUDA vs `66.524s` best CPU `t16` (**2.79x**; lightcone `3.52x`).
   - `e_integral_768` (10-node lightcone): `94.743s` CUDA (`21.6 GiB` VRAM) vs `590.890s` CPU `t32` (**6.24x** total / **10.98x** lightcone; GPU IC is `3.3x` slower at `768^3` due to host PRNG + H2D/D2H).
   - `l_integral_192`: `3.285s` vs `6.373s` (`t16`, **1.94x**); `dexm_esf_96`: `0.864s` vs `2.778s` (`t8`, **3.22x**); `chmf_sampler_96`: `1.750s` (Philox) vs `4.742s` (`t16`, **2.71x**).
   - `mcg_minihalos_192`: `28.314s` (`cuda_t8`) vs `33.338s` (`cpu_t8`, `1.18x`) vs `20.346s` (`cpu_t16`, `0.72x`), highlighting hybrid CPU/GPU thread sensitivity on host-remaining MCG/CLASS work.
   - **FMA Ablation (`--fmad=false` vs `--fmad=true`)**: Runtime within `0.4%` (`23.515s` vs `23.421s` at `384^3`), identical global $T_{21}$ extrema, comparable accuracy (`7.77e-5` vs `7.98e-5` voxel rel RMS).
   - **ADACS PR #670 Isolated Build**: **BLOCKED** on `phy-gpus` due to missing `meson`, `ninja`, `cmake`, and `nanobind`.

## Next Suggested Action
- Cherry-pick the `cuda_runtime.cu` / `cuda_radiation.cu` fixes and new test/validation modules onto `cuda-native-v432`, and open an upstream Draft PR structured around the staged Meson/nanobind porting roadmap in `reports/upstream-validation/portability.md`.
