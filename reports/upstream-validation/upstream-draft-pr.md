# Upstream Draft PR Template (Ready to Paste)

> Target: `HainaHuang729:cuda-native-v432` -> `21cmfast/21cmFAST:main` (reference `gpu-build-v4`, PR `#622`, PR `#670`, Draft PR `#842`).
> Raw logs, JUnit XMLs, Compute Sanitizer traces, and 128-/512-seed JSONs live on [`validation/upstream-v432`](https://github.com/HainaHuang729/21cmFAST/tree/validation/upstream-v432/reports/upstream-validation) so `cuda-native-v432` only carries code and tests.

## Suggested PR Title

```text
Native CUDA + cuFFT backend on v4.3.2 (reference for gpu-build-v4 / #842)
```

## Suggested PR Body (Markdown)

```markdown
I've been working on a native C/CUDA + cuFFT GPU backend on top of `21cmFAST v4.3.2`, covering the full pipeline (`2.15x–3.28x` faster on `96^3–384^3` boxes and `6.24x` end-to-end / `10.98x` lightcone at `768^3/256^3`) and passing the historical PR #670 `E-INTEGRAL`, `CONST-ION-EFF`, and `MINIMIZE_MEMORY` cases.

Since upstream is migrating to Meson + nanobind in #842 (`gpu-build-v4`), I'm opening this as a Draft PR mainly to share the working code and validation results and see which parts make sense to extract into smaller Meson-based PRs.

## What is in this branch

- Compile-time and runtime toggles (`USE_CUDA`, `P21_USE_CUDA`, `CUDA_FAST_HALO_SAMPLER`) plus `P21CudaStats` kernel dispatch counters, with zero CUDA linkage when built CPU-only (`ldd` clean).
- Stream-ordered async memory pool capped at `min(VRAM / 2, 4 GiB)` and a 4-lane content-hashed host-buffer cache (`cuda_mempool.cu`), avoiding per-stage `cudaMalloc`/`cudaFree` calls and pointer-only cache assumptions.
- 32-entry LRU cuFFT plan cache and GPU evaluation for all 6 k-space filters, including `filter_type == 5` (`SPHERICAL_SHELL_MULTIPLE_SCATTERING`, `2F3`) (`cuda_cufft.cu`).
- GPU implementations of `InitialConditions` (GSL-exact IC PRNGs), `PerturbedField`, Eulerian/Lagrangian `EmissivityFields`, batched `RadiationFields`, `SpinTemperatureBox`, `IonisationBox` (`IONISE_ENTIRE_SPHERE` EDT + MHR00 recombinations), `BrightnessTemp`, `DEXM-ESF`, `PerturbedHaloCatalog`, and an opt-in 4-method `CHMF-SAMPLER` using stateless `P21PhiloxRng`.

## Validation

Tested on an RTX A6000 (48 GiB) + Threadripper PRO 5975WX with default `--fmad=false`:

- **Test suite and PR #670 regressions**: `123 passed, 1 xfailed` with CUDA enabled and with `P21_USE_CUDA=0`; CPU-only build runs `23 passed, 100 skipped, 1 xfailed`. `E-INTEGRAL` and `CONST-ION-EFF` match CPU global $T_{21}$ extrema indices/redshifts exactly, `MINIMIZE_MEMORY` has `0.000 mK` difference, and `test_photoncons.py` passes.
- **Philox RNG (`P21PhiloxRng`)**: Extracted directly from `cuda_sampler.cu` and checked bitwise against Random123 `Philox4x32-10` KATs (`3/3` official + `1,000/1,000` random vectors); invariant across launch block sizes `32..1024`; passes Uniform, Gaussian (+ tail), Poisson, and 4-method count/emit checks.
- **512-seed `CHMF-SAMPLER` ensemble**: With default `USE_CUDA=True` (CPU GSL halo sampler, `3.29x` speedup), all `18/18` HMF bins pass within the `±3.0%` 95% CI alongside globals and $\Delta^2_{21}$. With opt-in `CUDA_FAST_HALO_SAMPLER=True` (GPU Philox, `4.12x` speedup), all mean and redshift-resolved globals (`max |CI| <= 0.389%`), bulk halos, $\Delta^2_{21}$, and `16/18` HMF bins pass, with one high-mass tail bin still outside `±3%` (details below).
- **Memory safety and lifecycle**: `compute-sanitizer` (`memcheck --leak-check full`, `initcheck`, `synccheck`, `racecheck`) reports `0 errors` and `0 bytes leaked`. A 100-iteration alternating soak ends at `25,238` allocs == `25,238` frees (`0` pool bytes held after cleanup). Includes `pthread_atfork` guards and full 9-array active-byte hashing for `RadiationFieldsSetup`.
- **Speedups vs best multi-thread CPU**: `2.15x–3.28x` across `96^3–384^3` runs, and `6.24x` end-to-end (`10.98x` lightcone) at `768^3/256^3` (`21.13 GiB` peak VRAM).

All raw logs, JSON outputs, and per-commit provenance are on [`validation/upstream-v432`](https://github.com/HainaHuang729/21cmFAST/blob/validation/upstream-v432/reports/upstream-validation/validation-summary.md).

## Possible way to split this into Meson/nanobind PRs

If porting piece by piece into `#842` / `gpu-build-v4` (notes in [`portability.md`](https://github.com/HainaHuang729/21cmFAST/blob/validation/upstream-v432/reports/upstream-validation/portability.md)), one natural order would be:

1. Test harness + standalone `philox_rng.cuh` (KATs, PR #670 regressions, `P21CudaStats` checks).
2. Async mempool + runtime lifecycle (`cuda_mempool.cu`, `cuda_runtime.cu`) + cuFFT LRU cache & GPU `2F3` filter (`cuda_cufft.cu`).
3. Batched `RadiationFields` + `SpinTemperatureBox` + `EmissivityFields`.
4. Full `IonisationBox` + MHR00 inhomogeneous recombinations.
5. Opt-in GPU `CHMF-SAMPLER` + `DEXM-ESF` + `PerturbedHaloCatalog`.

## Open issues and caveats

- `CUDA_FAST_HALO_SAMPLER` high-mass tail: at `N = 512`, `halo_desc_z9p5 [10.75, 11.00)` (~`21.8` halos/box) is `-3.407%` (`95% CI = [-5.908%, -0.823%]`) and `halo_prog_z11p5 [10.25, 10.50)` is `INCONCLUSIVE` (`+1.264%`, `CI = [-1.090%, +3.687%]`). Default `USE_CUDA=True` passes `18/18` bins, so the GPU halo sampler stays opt-in until `sample_dndm_inv_dev` (or an `N = 1024` run) settles that bin.
- Multiprocessing / threading: tested and supported with `multiprocessing` `"spawn"` (one simulation per process). Multi-threaded `fork()` and concurrent simulations in the same process are unsupported, and GCC `libgomp` post-fork behavior with `N_THREADS > 1` is unchanged.
- No direct benchmark against PR #670 / #842 yet: our cluster did not have `meson`, `ninja`, `cmake`, or `nanobind` installed.
- Large-box overhead still to trim: host buffer hashing takes `79 ms` on a `768^3` float32 grid (dirty-bit tracking would avoid this), and `768^3` IC takes `41.7s` vs `12.5s` on CPU because of host GSL PRNG + H2D/D2H copies.

## Detailed metrics and artifacts

<details>
<summary>1. PR #670 regression parity numbers (96^3 / 32^3, E-INTEGRAL &amp; CONST-ION-EFF)</summary>

Checked in `tests/test_cuda_upstream_regressions.py` with `rtol=0.0, atol=0.1` (`0.1 mK`) and aligned finite `k`-bins > 0; `96^3/32^3` telemetry from [`pr670_regressions.json`](https://github.com/HainaHuang729/21cmFAST/blob/validation/upstream-v432/reports/upstream-validation/regression/pr670_regressions.json):

| Scenario (`96^3 / 32^3`) | Lowres Density Corr | Global $T_{21}$ Max Abs Diff | Global $T_{21}$ Extrema Match | Voxel $T_{21}$ Rel RMS | $\Delta^2_{21}(k)$ Max Rel Diff | `MINIMIZE_MEMORY` Delta |
| --- | --- | --- | --- | --- | --- | --- |
| `E-INTEGRAL` | `0.9999999999999761` | `0.00155 mK` | Exact (`max z=[21.27, 8.55]`, `min z=[13.03, 6.02]`) | `1.68e-5` | `9.88e-5` | `0.000 mK` (`0.0` voxel RMS) |
| `CONST-ION-EFF` | `0.9999999999999761` | `0.00254 mK` | Exact (`max z=[23.05, 11.03]`, `min z=[16.68, 7.19]`) | `2.55e-5` | `1.08e-4` | — |

</details>

<details>
<summary>2. Single-node CPU vs. CUDA benchmarks (RTX A6000 48 GiB, Threadripper PRO 5975WX)</summary>

Core suites measured on node `a1` (`native_cuda_benchmarks_final.json`); `768^3` probe, `mcg_minihalos_192`, and `--fmad=true` ablation measured on node `a4` (`native_cuda_benchmarks.json`, `fma_ablation.json`):

| Suite | CUDA (median total) | Best CPU Baseline (median total) | Speedup vs Best CPU | Peak VRAM | Notes |
| --- | --- | --- | --- | --- | --- |
| `E-INTEGRAL` `192^3/64^3` | `7.104s` (`t8`) | `17.216s` (`t16`; `t8=21.32s`, `t1=83.08s`) | `2.42x` (`3.00x` `t8`) | `884 MiB` | `t32` CPU regresses (`32.65s`) from memory contention |
| `E-INTEGRAL` `384^3/128^3` | `24.960s` (`t8`) | `66.765s` (`t16`; `t8=89.39s`) | `2.67x` (`3.58x` `t8`) | `3.19 GiB` | Lightcone dominates runtime |
| `L-INTEGRAL` `192^3/64^3` | `3.320s` (`t8`) | `7.151s` (`t8`; `t16=7.35s`) | `2.15x` | `756 MiB` | Clean multi-thread scaling |
| `DEXM-ESF` `96^3/32^3` | `0.871s` (`t8`) | `2.861s` (`t8`; `t16=3.05s`) | `3.28x` | `354 MiB` | Low H2D/D2H overhead |
| `CHMF-SAMPLER` `96^3/32^3` | `1.773s` (Philox) / `2.051s` (GSL) | `5.032s` (`t16`; `t8=5.81s`) | `2.84x` (`3.28x` `t8`) | `1.38 GiB` | Philox avoids `174 MiB` H2D halo upload |
| `E-INTEGRAL` `768^3/256^3` 10-node LC | `94.743s` (`t16`) | `590.890s` (`t32`) | `6.24x` (`10.98x` LC) | `21.13 GiB` | IC `0.30x` (`41.7s` vs `12.5s`) due to host GSL PRNG + `3.5 GiB` H2D / `32.8 GiB` D2H |
| `ACG/MCG` `192^3/64^3` `CLASS+FLUCTS` | `28.314s` (`cuda_t8`) | `20.346s` (`cpu_t16`; `t8=33.34s`) | `1.18x` (`t8`) / `0.72x` (`t16`) | `724 MiB` | Host-remaining CLASS/MCG steps need `N_THREADS=16` |

</details>

<details>
<summary>3. Validation files (validation/upstream-v432)</summary>

- Validation root: [`reports/upstream-validation`](https://github.com/HainaHuang729/21cmFAST/tree/validation/upstream-v432/reports/upstream-validation)
- [`validation-summary.md`](https://github.com/HainaHuang729/21cmFAST/blob/validation/upstream-v432/reports/upstream-validation/validation-summary.md): Commit-attributed ledger (`PASS` / `FAIL` / `INCONCLUSIVE` / `BLOCKED` / `NOT RUN`)
- [`portability.md`](https://github.com/HainaHuang729/21cmFAST/blob/validation/upstream-v432/reports/upstream-validation/portability.md): Component-by-component Meson/nanobind extraction notes
- [`protocol_stage2_n512.md`](https://github.com/HainaHuang729/21cmFAST/blob/validation/upstream-v432/reports/upstream-validation/ensemble/protocol_stage2_n512.md), [`stage2_summary_n512.json`](https://github.com/HainaHuang729/21cmFAST/blob/validation/upstream-v432/reports/upstream-validation/ensemble/stage2_summary_n512.json), [`stage2_raw_512seed.json`](https://github.com/HainaHuang729/21cmFAST/blob/validation/upstream-v432/reports/upstream-validation/ensemble/stage2_raw_512seed.json)
- [`philox_validation_final.json`](https://github.com/HainaHuang729/21cmFAST/blob/validation/upstream-v432/reports/upstream-validation/rng/philox_validation_final.json), [`gpu_dispatch_audit_final.json`](https://github.com/HainaHuang729/21cmFAST/blob/validation/upstream-v432/reports/upstream-validation/regression/gpu_dispatch_audit_final.json)
- [`sanitizer_summary_final.json`](https://github.com/HainaHuang729/21cmFAST/blob/validation/upstream-v432/reports/upstream-validation/memory/sanitizer_summary_final.json), [`soak_100_iters_final.json`](https://github.com/HainaHuang729/21cmFAST/blob/validation/upstream-v432/reports/upstream-validation/memory/soak_100_iters_final.json)

</details>

Let me know which pieces would be most helpful to port into `#842` / `gpu-build-v4` first.
```
