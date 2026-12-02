# Pre-Registered Statistical Acceptance Protocol — CHMF-SAMPLER Ensemble Validation (Phase 3)

**Written BEFORE running the 32 / 64 / 128-seed ensemble experiments.**

## 1. Fixed Simulation Configuration

Reusing the 8-seed `CHMF-SAMPLER` configuration from `run_large_and_ps_bench.py`:
- `DIM = 96`, `HII_DIM = 32`, `BOX_LEN = 84.0` Mpc
- `node_redshifts = [11.5, 11.0, 10.5, 10.0, 9.5]`
- `SOURCE_MODEL = "CHMF-SAMPLER"`, `USE_UPPER_STELLAR_TURNOVER = True`
- `USE_TS_FLUCT = True`, `RECOMB_MODEL = "inhomogeneous"`, `R_BUBBLE_MAX = 50.0`
- `HII_FILTER = "spherical-tophat"`, `USE_EXP_FILTER = True`, `CELL_RECOMB = True`
- `USE_METALLICITY = True`, `Z_HEAT_MAX = 11.5`, `N_THREADS = 8`
- Lightcone: `RectilinearLightconer.between_redshifts(min_redshift=9.6, max_redshift=11.3)`
- Deterministic seed list: `seeds = list(range(81033, 81033 + 128))` (`81033..81160`), with checkpoints evaluated at prefixes $N = 32$, $N = 64$, and $N = 128$.

## 2. Modes Compared

- **Mode A (`cpu_gsl`)**: `USE_CUDA=False, CUDA_FAST_HALO_SAMPLER=False` (v4.3.2 CPU GSL baseline)
- **Mode B (`cuda_default`)**: `USE_CUDA=True, CUDA_FAST_HALO_SAMPLER=False` (CUDA fields + CPU GSL halo sampler)
- **Mode C (`cuda_fast_philox`)**: `USE_CUDA=True, CUDA_FAST_HALO_SAMPLER=True` (CUDA fields + GPU `P21PhiloxRng` halo sampler)

## 3. Conceptual Distinction

1. **Deterministic numerical agreement** (applicable to Mode B vs Mode A on identical GSL halo streams): single-seed fields and globals should agree to within floating-point / cuFFT rounding tolerances.
2. **Stochastic ensemble agreement** (applicable to Mode C vs Mode A, since Philox and GSL generate independent pseudorandom realizations): single-seed voxel parity is NOT expected and MUST NOT be used as a pass/fail metric.
3. **Scientific equivalence within predefined tolerances**: Mode C (and Mode B) are evaluated against Mode A via ensemble mean differences, paired and unpaired effect sizes (Cohen's $d$), and 10,000-resample 95% bootstrap confidence intervals. Statistical non-significance ($p > 0.05$) alone is never treated as proof of equivalence.

## 4. Pre-Registered Acceptance Criteria (at $N \ge 64$)

| Observable | Metric | Pre-Registered Tolerance |
| --- | --- | --- |
| Global $T_{21}$ (lightcone node mean) | 95% bootstrap CI of $(\mu_{\mathrm{GPU}} - \mu_{\mathrm{CPU}})$ | Within $\pm 0.5\text{ mK}$ AND $\pm 1.0\%$ relative; $|d| < 0.25$ |
| Global $x_{\mathrm{HI}}$ (lightcone node mean) | 95% bootstrap CI of $(\mu_{\mathrm{GPU}} - \mu_{\mathrm{CPU}})$ | Within $\pm 0.005$ absolute AND $\pm 1.0\%$ relative; $|d| < 0.25$ |
| Global $T_s$ (lightcone node mean) | 95% bootstrap CI of $(\mu_{\mathrm{GPU}} - \mu_{\mathrm{CPU}}) / \mu_{\mathrm{CPU}}$ | Within $\pm 1.0\%$ relative; $|d| < 0.25$ |
| Halo number density $n_{\mathrm{halo}}$ ($z=9.5$ desc & $z=11.5$ prog) | 95% bootstrap CI of relative mean diff | Within $\pm 2.0\%$ |
| Total halo mass density $M_{\mathrm{tot}}/V$ ($z=9.5$ & $z=11.5$) | 95% bootstrap CI of relative mean diff | Within $\pm 2.0\%$ |
| `sfrd_acg` (lightcone node mean) | 95% bootstrap CI of relative mean diff | Within $\pm 2.0\%$ |
| Halo Mass Function $\mathrm{d}n/\mathrm{d}\log_{10}M$ (bins with $\ge 20$ mean halos/box) | 95% bootstrap CI of relative mean diff | Within $\pm 3.0\%$ |
| 21-cm power spectrum $\Delta^2_{21}(k)$, $k \in [0.1, 1.0]\,\text{Mpc}^{-1}$ | Ensemble mean ratio & max bin rel diff | Median relative mean diff $< 2.0\%$, max bin rel diff $< 5.0\%$ |
