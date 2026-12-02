# Upstream Validation Artifacts (`cuda-native-v432` vs. 21cmFAST v4.3.2 & ADACS GPU)

Directory of reproducible experimental logs, raw JSON telemetry, statistical analyses, and upstream integration reports on branch `validation/upstream-v432` (branched from `cuda-native-v432` at `4d0ac62c3b8b7ee04f84198b4e790d7f1b2afaba`, CPU baseline `e4bd43be6b87790e26f2b976b74b68c9a80e6222`, final verified code+test commit `9eea7732dceddb88306d85f64127f44fd8d949c0`).

> **Integrity Note**: Pre-existing Phase 0–3 reports (`reports/phase0-cufft-baseline.json`, `reports/phase2-eulerian-benchmark.json`, `reports/phase3-lagrangian-benchmark.json`) and Stage-1 `ensemble/{summary_n{8,32,64,128}.json,raw_128seed.json}` remain completely unmodified.

---

## Directory Index

| Path | Description |
| --- | --- |
| [`validation-summary.md`](validation-summary.md) | Complete validation report with commit-by-commit attribution (`4d0ac62`, `4bc40215`, `8573a1ff`, `9eea7732`) and `PASS`/`FAIL`/`INCONCLUSIVE`/`BLOCKED`/`NOT RUN` classifications. |
| [`portability.md`](portability.md) | 10-component portability evaluation for upstream Meson + nanobind architecture. |
| [`issue-update.md`](issue-update.md) | Concise status summary for `HainaHuang729/21cmFAST#1`. |
| [`upstream-pr-addendum.md`](upstream-pr-addendum.md) | Technical addendum ready for an upstream 21cmFAST Draft PR. |
| [`upstream-draft-pr.md`](upstream-draft-pr.md) | Copy-paste-ready GitHub Draft PR template. |
| [`environment.json`](environment.json) | Audited hardware, driver, CUDA 12.6, GCC 13.3, GSL 2.7, FFTW 3.3.10, and build metadata. |
| [`source-comparison.md`](source-comparison.md) | Line-level source comparison against upstream `gpu-build-v4` (`6e749b5`) and PR #670 (`f303ad38`). |
| [`final_build_cpu.log`](final_build_cpu.log), [`final_build_cuda.log`](final_build_cuda.log), [`ldd_cpu_final.txt`](ldd_cpu_final.txt), [`ldd_cuda_final.txt`](ldd_cuda_final.txt) | Final `9eea7732` CPU/CUDA (`--fmad=false`) CFFI compilation logs and `ldd` linkage checks (plus initial `build_*.log`, `build_cuda_fmad_true.log`). |
| `regression/` | Pre-patch (`4d0ac62`) suites & `pr670_*`, plus final `9eea7732` 8-file P0 matrix (`final_cpu_only.*`, `final_cuda_disabled.*`, `final_cuda_enabled.*`) and [`gpu_dispatch_audit_final.json`](regression/gpu_dispatch_audit_final.json). |
| `rng/` | Phase 2 `P21PhiloxRng` validation (`9eea7732`: [`philox_validation_final.json`](rng/philox_validation_final.json), `philox_script_final.log`; plus initial `philox_validation.json`). |
| `ensemble/` | Stage-1 (`4bc40215`: [`protocol.md`](ensemble/protocol.md), `summary_n{8,32,64,128}.json`, `raw_128seed.json`) **and** Stage-2 (`8573a1ff`: [`protocol_stage2_n512.md`](ensemble/protocol_stage2_n512.md), `stage2_summary_n{128,256,512}.json`, `stage2_raw_512seed.json`, `stage2_merge.log`, `shards_512/*.log`). |
| `memory/` | Final `9eea7732` [`soak_100_iters_final.json`](memory/soak_100_iters_final.json), [`sanitizer_summary_final.json`](memory/sanitizer_summary_final.json), `sanitizer_{memcheck,initcheck,synccheck,racecheck}_final.log` (plus earlier `fingerprint_overhead.json`, `residency*.log`). |
| `benchmarks/` | Final `9eea7732` [`native_cuda_benchmarks_final.json`](benchmarks/native_cuda_benchmarks_final.json), [`upstream_adacs_build_final.log`](benchmarks/upstream_adacs_build_final.log) (`BLOCKED`), and full `4bc40215` `a4` benchmarks (`native_cuda_benchmarks.json`). |
| `fma-ablation/` | Phase 6 `--fmad=false` vs `--fmad=true` (`4bc40215`: `fma_ablation.json`, `fmad_true_pytest.log`). |
