# Pre-Registered Statistical Acceptance Protocol — Stage 2 (`N = 512` Seeds)

**Written BEFORE running the `N = 512` seed Stage-2 ensemble experiment.**
All Stage-1 `N = 32 / 64 / 128` artifacts (`summary_n{8,32,64,128}.json`, `raw_128seed.json`) remain untouched and preserved alongside Stage-2 outputs (`stage2_summary_n{128,256,512}.json`, `stage2_raw_512seed.json`).

## 1. Fixed Experimental Design & Sample Size

- **Fixed grid & astrophysics**: Exact same configuration as Stage 1 (`DIM = 96`, `HII_DIM = 32`, `BOX_LEN = 84.0` Mpc, `node_redshifts = [11.5, 11.0, 10.5, 10.0, 9.5]`, `SOURCE_MODEL = "CHMF-SAMPLER"`, `USE_UPPER_STELLAR_TURNOVER = True`, `USE_TS_FLUCT = True`, `RECOMB_MODEL = "inhomogeneous"`, `R_BUBBLE_MAX = 50.0`, `HII_FILTER = "spherical-tophat"`, `USE_EXP_FILTER = True`, `CELL_RECOMB = True`, `USE_METALLICITY = True`, `Z_HEAT_MAX = 11.5`, `N_THREADS = 8`, `HALO_CATALOG_MEM_FACTOR = 1.6`).
- **Pre-fixed Stage-2 sample size**: `N = 512` deterministic seeds (`range(81033, 81033 + 512)` = `81033..81544`), evaluated at cumulative checkpoints `N = 128`, `N = 256`, and `N = 512`.
  - Why `512` (`4×` Stage-1 `128`): halving standard errors on sparse massive HMF tail bins (`~27 halos/box`) from `SE ≈ 2.95%` (`CI95 ≈ ±5.8%`) to `SE ≈ 1.48%` (`CI95 ≈ ±2.9%`) tests whether the Stage-1 HMF tail CIs (`±5.8–6.8%` on bins `[10.50,10.75)`, `[10.75,11.00)`, `[10.00,10.25)`, `[10.25,10.50)`) shrink inside the unchanged `±3.0%` equivalence bar or expose a real systematic discrepancy. (If cluster budget permits a subsequent Stage-3 expansion to `N = 1024`, it will be pre-registered separately; no dynamic peeking or stopping rules are used.)

## 2. Bootstrap & Equivalence Rules (Unchanged Thresholds)

- **Resampling unit**: Paired independent seeds (`seeds = 81033..81544`), resampled 10,000 times (`_paired_summary`).
- **Denominator uncertainty in relative CIs**: Relative bootstrap CIs are computed from the paired **ratio-of-means** distribution across bootstrap resamples:
  `delta_bar_boot / abs(mu_cpu_boot)`, capturing Monte Carlo uncertainty in the CPU denominator `mu_cpu` (fixed-denominator CIs are also saved purely as a diagnostic field `rel_diff_boot95_ci_fixed_denom`).
- **Pre-registered tolerances (MUST NOT be relaxed)**:
  - Global $T_{21}$ (ensemble node-mean AND redshift-resolved checks across `z = 11.5, 11.0, 10.5, 10.0, 9.5`): 95% CI within `±0.5 mK` and `±1.0%`, `|Cohen's d| < 0.25`.
  - Global $x_{\mathrm{HI}}$ (node-mean AND redshift-resolved): 95% CI within `±0.005` and `±1.0%`, `|d| < 0.25`.
  - Global $T_s$ (node-mean AND redshift-resolved): 95% CI within `±1.0%`, `|d| < 0.25`.
  - `sfrd_acg` (node-mean AND redshift-resolved): 95% CI within `±2.0%`.
  - Bulk halo number density $n_{\mathrm{halo}}$ & total mass density $M_{\mathrm{tot}}/V$ (`z=9.5` desc & `z=11.5` prog): 95% CI within `±2.0%`.
  - **HMF mass bins ($\ge 20$ mean CPU halos/box)**: 95% CI strictly within **`±3.0%`** (not relaxed!).
  - 21-cm power spectrum $\Delta^2_{21}(k)$, $k \in [0.1, 1.0]\,\text{Mpc}^{-1}$ (aligned finite `k`-bins > 0): median rel mean diff `< 2.0%`, max bin rel mean diff `< 5.0%`.
- **Decision rule**:
  - `PASS`: All global, bulk halo, power spectrum, AND every HMF bin (`>= 20` halos/box) satisfy their pre-registered 95% CI tolerances.
  - `PARTIAL PASS / HMF TAIL INCONCLUSIVE`: All globals, bulk halo densities, and power spectrum pass, and failing HMF bins remain limited to low-count exponential-tail bins whose 95% CIs still span `±3.0%` without a statistically established bias exceeding `3%`.
  - `FAIL`: Any non-tail observable violates tolerance or an HMF bin CI establishes a discrepancy beyond threshold.
