# Upstream Validation Review Update (`validation/upstream-v432`, Code SHA `9eea7732`)

Targeted review fixes, P0 fork-safety & cache hardenings, Philox smoke tests, stricter regression assertions, final-SHA re-verification, and an expanded **Stage-2 `N = 512` seed `CHMF-SAMPLER` ensemble** have been completed on `validation/upstream-v432` (while leaving `cuda-native-v432` untouched at `4d0ac62`).

## Commit Provenance & Status Summary

- **Code + Tests Final Commit**: `9eea7732dceddb88306d85f64127f44fd8d949c0` (C/CUDA fixes in `ba4efef7`; test fixes in `8573a1ff` & `9eea7732`).
- **Stage-2 `N = 512` Ensemble Commit**: `8573a1ffa0b109fe3cba881947ca5807ad703ddb` (identical `src/py21cmfast/src/cuda/*` and `devel/run_chmf_ensemble_validation.py` as `9eea7732`).

| Scope | Commit SHA | Verdict | Details |
| --- | --- | --- | --- |
| 3-Config 8-File P0 Matrix (`--fmad=false`) | `9eea7732` | **PASS** | `cpu_only`: `23/100/1`; `cuda_disabled`: `123/1`; `cuda_enabled`: `123/1` |
| GPU Kernel Dispatch Audit | `9eea7732` | **PASS** | `0` GPU runs when disabled; full `ic/perturb/spin_temp/ion/sampler/dexm` counts when enabled |
| `P21PhiloxRng` KAT, Streams & Smoke Tests | `9eea7732` | **PASS** | Direct verbatim extraction from `cuda_sampler.cu` (`SHA256: edd5905dfc...`), `overall_status: PASS` |
| 100-Iter Soak & 4-Tool `compute-sanitizer` | `9eea7732` | **PASS** | `25,238 == 25,238`, `post_cleanup_alloc_minus_free=0`; `0` errors/leaks/hazards across all 4 sanitizer tools |
| Key Benchmarks (`e192,e384,l192,dexm96,chmf96` on `a1`) | `9eea7732` | **PASS** | `2.42x–3.28x` vs best CPU (`3.00x–3.58x` vs matched `t8`) |
| Stage-2 `N=512` `cuda_default` (`GSL`) vs `cpu_gsl` | `8573a1ff` | **PASS** | `18/18` HMF bins pass `±3.0%` CI, plus mean & redshift-resolved globals, bulk halos, $\Delta^2_{21}$ (`3.29x` speedup) |
| Stage-2 `N=512` `cuda_fast_philox` vs `cpu_gsl` | `8573a1ff` | **PARTIAL PASS / HMF TAIL INCONCLUSIVE** | All mean & 5-node `z`-resolved globals, bulk halos, $\Delta^2_{21}$, and `16/18` HMF bins pass (`4.12x` speedup); `prog [10.25,10.50)` **INCONCLUSIVE** (`+1.264%`, `CI=[-1.090%, +3.687%]`); `desc [10.75,11.00)` **FAILS** `±3%` CI (`-3.407%`, `CI=[-5.908%, -0.823%]`) |
| ADACS PR #670 Isolated Build / CHPC | `9eea7732` | **BLOCKED** | Missing `meson`/`ninja`/`cmake`/`nanobind` on `phy-gpus`; CHPC login FS error |
| `e768`, `mcg192`, FMA ablation, Fingerprint | `4bc40215` | **NOT RUN on `9eea7732`** | Retained with `4bc40215` attribution; Stage-3 `N=1024` & Windows `NOT RUN` |

## Architecture & Review Hardening Notes

1. **Fork Safety (`cuda_runtime.cu`, `cuda_mempool.cu`, `cuda_radiation.cu`)**: Uses `pthread_atfork` + POSIX `pthread_mutex_t` and lock-free atomic PID/fork detection *before* locking `g_runtime_mu` across all entry points, recording PID prior to the first `cudaGetDeviceCount` call (covering probe-only, partial init fail, full init, post-cleanup fork, and child `Array` finalizers). **`multiprocessing` `"spawn"` is recommended**; arbitrary multi-threaded `fork()` and `libgomp` `N_THREADS>1` post-fork deadlocks are **not** supported or fixed.
2. **`RadiationFieldsSetup` Cache (`cuda_radiation.cu`, `cuda_api.h`)**: Validates all 9 host pointers, hashes exact active byte ranges (`(x_int_NXHII-1)` for `inverse_diff` and `freq_int_*_tbl_diff`), invalidates all 9 pointers, holds `g_rad_mu` across lookup+upload+emplace, and explicitly documents that **concurrent in-process simulations across host threads are not supported**.
3. **Philox Counter & Substream Audit (`cuda_sampler.cu`)**: Documents the 56-bit block counter + 8-bit `substream` (`0..255`, masked `& 0xFFU`) + 64-bit `stream_id` layout and enforces `{0, 1}` production substreams via `static_assert`.
