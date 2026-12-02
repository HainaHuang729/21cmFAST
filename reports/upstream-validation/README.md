# Upstream Validation Artifacts (`cuda-native-v432` vs. 21cmFAST v4.3.2 & ADACS GPU)

Directory of reproducible experimental logs, raw JSON telemetry, statistical analyses, and upstream integration reports generated on branch `validation/upstream-v432` (forked from `cuda-native-v432` at `4d0ac62c3b8b7ee04f84198b4e790d7f1b2afaba`, CPU baseline `e4bd43be6b87790e26f2b976b74b68c9a80e6222`).

> **Integrity Note**: Pre-existing Phase 0–3 reports (`reports/phase0-cufft-baseline.json`, `reports/phase2-eulerian-benchmark.json`, `reports/phase3-lagrangian-benchmark.json`) remain completely unmodified.

---

## Directory Index

| Path | Description |
| --- | --- |
| [`validation-summary.md`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/validation-summary.md) | Complete English scientific & engineering validation report covering Phases 0–7. |
| [`portability.md`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/portability.md) | 10-component portability evaluation for upstream Meson + nanobind architecture. |
| [`issue-update.md`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/issue-update.md) | Draft progress update ready to paste into `HainaHuang729/21cmFAST#1`. |
| [`upstream-pr-addendum.md`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/upstream-pr-addendum.md) | Draft technical addendum ready for an upstream 21cmFAST Draft PR. |
| [`upstream-draft-pr.md`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/upstream-draft-pr.md) | Complete copy-paste-ready GitHub Draft PR template (title, body, benchmarks, roadmap, checklist). |
| [`environment.json`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/environment.json) | Audited hardware, driver, CUDA 12.6, GCC 13.3, GSL 2.7, FFTW 3.3.10, and build metadata. |
| [`source-comparison.md`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/source-comparison.md) | Line-level source comparison against upstream `gpu-build-v4` (`6e749b5`) and PR #670 (`f303ad38`). |
| [`build_cpu.log`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/build_cpu.log), [`build_cuda.log`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/build_cuda.log), [`build_cuda_fmad_true.log`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/build_cuda_fmad_true.log) | Full CFFI compilation logs for all 3 build configurations (`ldd_cpu.txt`, `ldd_cuda.txt`). |
| `regression/` | Phase 1 test matrix logs & JUnit XMLs (`cpu_only_*`, `cuda_disabled_*`, `cuda_enabled_*`), 6 isolated `photoncons_*` logs/XMLs, `pr670_junit.xml`, `pr670_regressions.json`, post-fix `phase2_postfix.*`. |
| `rng/` | Phase 2 `P21PhiloxRng` validation: `philox_validation.json`, `philox_script.log`, `philox_pytest.log`, `philox_junit.xml`. |
| `ensemble/` | Phase 3 CHMF-SAMPLER ensemble: pre-registered [`protocol.md`](file:///Users/amadeus/Documents/ChatGPT/21cmFAST/reports/upstream-validation/ensemble/protocol.md), `summary_n{8,32,64,128}.json`, `raw_128seed.json`, `ensemble.log`. |
| `memory/` | Phase 4 residency tests (`residency_prefix.*`, post-fix `residency.*`), `soak_100_iters.json`, `fingerprint_overhead.json`, CUDA `compute-sanitizer` logs (`memcheck`, `initcheck`, `synccheck`, `racecheck`) & `sanitizer_summary.json`. |
| `benchmarks/` | Phase 5 pinned `a4` benchmarks (`native_cuda_benchmarks.json`, `native_cuda_benchmarks.log`) and ADACS PR #670 isolated build log (`upstream_adacs_build.log` — `BLOCKED`). |
| `fma-ablation/` | Phase 6 `--fmad=false` vs `--fmad=true` comparison (`fma_ablation.json`, `fma_ablation.log`) and `--fmad=true` pytest suite (`fmad_true_pytest.log`, `fmad_true_junit.xml`). |

---

## Reproducible Commands (Cluster Linux `phy-gpus` / `sm_86`)

```bash
# Build CPU-only vs CUDA (--fmad=false / --fmad=true)
USE_CUDA=0 python build_cffi.py
USE_CUDA=1 CUDA_ARCHS=86 python build_cffi.py

# Phase 1: 3-config matrix & PR #670 regressions
PYTHONPATH=src P21_USE_CUDA=0 python -m pytest -v tests/test_global_evolution.py tests/test_cuda_phase1.py tests/test_cuda_phase2.py tests/test_cuda_phase3.py tests/test_photoncons.py
PYTHONPATH=src P21_USE_CUDA=1 python -m pytest -v tests/test_cuda_upstream_regressions.py
PYTHONPATH=src P21_USE_CUDA=1 python devel/run_pr670_regressions.py

# Phase 2: Philox4x32-10 RNG validation
PYTHONPATH=src P21_USE_CUDA=1 python devel/run_philox_validation.py
PYTHONPATH=src P21_USE_CUDA=1 python -m pytest -v tests/test_cuda_philox_rng.py

# Phase 3: CHMF-SAMPLER 32/64/128-seed statistical ensemble
PYTHONPATH=src P21_USE_CUDA=1 P21_ENSEMBLE_SEEDS=128 python devel/run_chmf_ensemble_validation.py

# Phase 4: Memory safety, residency, 100-iter soak, fingerprint cost, and Compute Sanitizer
PYTHONPATH=src P21_USE_CUDA=1 python -m pytest -v tests/test_cuda_memory_residency.py
PYTHONPATH=src P21_USE_CUDA=1 P21_SOAK_ITERS=100 python devel/validate_memory_soak.py
python devel/bench_fingerprint_overhead.py
for tool in "memcheck --leak-check full" initcheck synccheck racecheck; do
  compute-sanitizer --tool $tool env PYTHONPATH=src P21_USE_CUDA=1 python devel/run_sanitizer_target.py
done

# Phase 5 & 6: Pinned-node benchmarks and FMA ablation
PYTHONPATH=src:. P21_USE_CUDA=1 python devel/run_upstream_benchmarks.py
python devel/run_fma_ablation.py
```
