"""Phase 3 CHMF-SAMPLER expanded ensemble validation (32, 64, and 128 seeds)."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from powerbox import get_power

import py21cmfast as p21
from py21cmfast.c_21cmfast import ffi, lib
from py21cmfast.drivers._global_initialization import (
    _GlobalInitManagerSingleton as manager,
)
from py21cmfast.lightconers import RectilinearLightconer

NODES = [11.5, 11.0, 10.5, 10.0, 9.5]
HMF_BIN_EDGES = np.arange(8.5, 11.75, 0.25)  # log10(M / Msun)
FIELDS = (
    "brightness_temp",
    "neutral_fraction",
    "xray_ionised_fraction",
    "kinetic_temp_neutral",
    "spin_temperature",
    "cumulative_recombinations",
)


def _make_inputs(seed: int, n_threads: int = 8) -> tuple[p21.InputParameters, RectilinearLightconer]:
    inputs = p21.InputParameters(random_seed=seed, node_redshifts=NODES).evolve_input_structs(
        SOURCE_MODEL="CHMF-SAMPLER",
        USE_UPPER_STELLAR_TURNOVER=True,
        DIM=96,
        HII_DIM=32,
        BOX_LEN=84.0,
        N_THREADS=n_threads,
        USE_TS_FLUCT=True,
        RECOMB_MODEL="inhomogeneous",
        R_BUBBLE_MAX=50.0,
        HII_FILTER="spherical-tophat",
        USE_EXP_FILTER=True,
        CELL_RECOMB=True,
        USE_METALLICITY=True,
        Z_HEAT_MAX=float(NODES[0]),
    )
    lc = RectilinearLightconer.between_redshifts(
        min_redshift=9.6,
        max_redshift=11.3,
        quantities=FIELDS,
        resolution=inputs.simulation_options.cell_size,
        cosmo=inputs.cosmo_params.cosmo,
    )
    return inputs, lc


def _vram_used_bytes() -> int:
    st = ffi.new("P21CudaStats *")
    lib.p21_cuda_get_stats(st)
    if st.total_mem_bytes > 0 and st.free_mem_bytes > 0:
        return int(st.total_mem_bytes - st.free_mem_bytes)
    return 0


def _halo_summary(masses: np.ndarray, vol_mpc3: float) -> dict[str, Any]:
    m = np.asarray(masses, dtype=np.float64)
    m = m[m > 0.0]
    counts, _ = np.histogram(np.log10(m) if m.size else np.array([]), bins=HMF_BIN_EDGES)
    dlogm = float(HMF_BIN_EDGES[1] - HMF_BIN_EDGES[0])
    hmf = (counts / vol_mpc3 / dlogm).tolist()
    return {
        "n_halos": int(m.size),
        "n_density_Mpc3": float(m.size / vol_mpc3),
        "total_mass_Msun": float(m.sum()),
        "mass_density_Msun_Mpc3": float(m.sum() / vol_mpc3),
        "hmf_counts": counts.tolist(),
        "hmf_dn_dlog10M": hmf,
    }


def _run_one(
    *, seed: int, mode_name: str, use_cuda: bool, fast_sampler: bool, work_dir: Path
) -> dict[str, Any]:
    inputs, lc_spec = _make_inputs(seed, n_threads=8)
    vol = float(inputs.simulation_options.BOX_LEN) ** 3 * float(
        inputs.simulation_options.NON_CUBIC_FACTOR
    )
    run_dir = work_dir / f"{mode_name}_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    h5_path = run_dir / "lc.h5"

    manager.free()
    lib.p21_cuda_registry_clear()
    lib.p21_cuda_reset_stats()

    with p21.config.use(
        USE_CUDA=use_cuda,
        CUDA_FAST_HALO_SAMPLER=fast_sampler,
        HALO_CATALOG_MEM_FACTOR=1.6,
        direc=str(run_dir / "cache"),
    ):
        # Explicit halo catalog summary at z=9.5 (descendant) and z=11.5 (progenitor via node chain)
        ics = p21.compute_initial_conditions(inputs=inputs, regenerate=True, write=False)
        desc = p21.determine_halo_catalog(
            redshift=9.5, initial_conditions=ics, inputs=inputs, regenerate=True, write=False
        )
        prog = desc
        for zp in (10.0, 10.5, 11.0, 11.5):
            prog = p21.determine_halo_catalog(
                redshift=zp,
                initial_conditions=ics,
                descendant_halos=prog,
                inputs=inputs,
                regenerate=True,
                write=False,
            )
        desc_sum = _halo_summary(desc.get("halo_masses"), vol)
        prog_sum = _halo_summary(prog.get("halo_masses"), vol)
        del ics, desc, prog

        manager.free()
        lib.p21_cuda_registry_clear()
        t0 = perf_counter()
        lc = p21.run_lightcone(inputs=inputs, lightconer=lc_spec, regenerate=True, write=False)
        t_compute = perf_counter() - t0
        lc.save(h5_path)
        t_total = perf_counter() - t0
        vram_bytes = _vram_used_bytes() if use_cuda else 0

    h5_path.unlink(missing_ok=True)
    # Clean cache directory immediately to respect home/tmp disk limits
    for p in (run_dir / "cache").glob("*"):
        p.unlink(missing_ok=True)

    ps = get_power(
        lc.lightcones["brightness_temp"],
        boxlength=lc.lightcone_dimensions,
        bins_upto_boxlen=True,
    )
    k = np.asarray(ps.bin_avg, dtype=np.float64)
    delta2 = (np.asarray(ps.power, dtype=np.float64) * k**3) / (2.0 * np.pi**2)

    gmeans = {
        g: float(np.mean(lc.global_quantities[g]))
        for g in ("brightness_temp", "neutral_fraction", "spin_temperature")
        if g in lc.global_quantities
    }
    if "sfrd_acg" in lc.global_quantities:
        gmeans["sfrd_acg"] = float(np.mean(lc.global_quantities["sfrd_acg"]))
    elif "sfrd" in lc.global_quantities:
        gmeans["sfrd_acg"] = float(np.mean(lc.global_quantities["sfrd"]))
    return {
        "seed": seed,
        "compute_seconds": float(t_compute),
        "total_with_save_seconds": float(t_total),
        "vram_used_bytes": int(vram_bytes),
        "globals_mean": gmeans,
        "halo_desc_z9p5": desc_sum,
        "halo_prog_z11p5": prog_sum,
        "k": k.tolist(),
        "delta2": delta2.tolist(),
    }


def _bootstrap_ci(diff: np.ndarray, rng: np.random.Generator, n_boot: int = 10000) -> list[float]:
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def _paired_summary(cpu_vals: np.ndarray, gpu_vals: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    diff = gpu_vals - cpu_vals
    c_mean = float(np.mean(cpu_vals))
    g_mean = float(np.mean(gpu_vals))
    c_std = float(np.std(cpu_vals, ddof=1))
    g_std = float(np.std(gpu_vals, ddof=1))
    d_std = float(np.std(diff, ddof=1))
    pooled = float(np.sqrt(0.5 * (c_std**2 + g_std**2)))
    cohen_d = float(np.mean(diff) / pooled) if pooled > 0 else 0.0
    paired_d = float(np.mean(diff) / d_std) if d_std > 0 else 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        rel_per_seed = np.where(np.abs(cpu_vals) > 0, diff / np.abs(cpu_vals), 0.0)
    ci_abs = _bootstrap_ci(diff, rng)
    ci_rel = [float(x / abs(c_mean)) if abs(c_mean) > 0 else 0.0 for x in ci_abs]
    return {
        "cpu_mean": c_mean,
        "cpu_std": c_std,
        "gpu_mean": g_mean,
        "gpu_std": g_std,
        "mean_diff": float(np.mean(diff)),
        "rel_mean_diff": float(np.mean(diff) / abs(c_mean)) if abs(c_mean) > 0 else 0.0,
        "median_rel_diff": float(np.median(rel_per_seed)),
        "abs_diff_boot95_ci": ci_abs,
        "rel_diff_boot95_ci": ci_rel,
        "cohen_d_unpaired": cohen_d,
        "cohen_d_paired": paired_d,
    }


def _summarize_prefix(
    records_by_mode: dict[str, list[dict[str, Any]]], n_seeds: int
) -> dict[str, Any]:
    rng = np.random.default_rng(12345 + n_seeds)
    sub = {m: recs[:n_seeds] for m, recs in records_by_mode.items()}
    k_ref = np.array(sub["cpu_gsl"][0]["k"], dtype=np.float64)
    k_win = np.isfinite(k_ref) & (k_ref >= 0.1) & (k_ref <= 1.0)

    mode_stats: dict[str, Any] = {}
    for m, recs in sub.items():
        ct = np.array([r["compute_seconds"] for r in recs], dtype=np.float64)
        tt = np.array([r["total_with_save_seconds"] for r in recs], dtype=np.float64)
        vr = np.array([r["vram_used_bytes"] for r in recs], dtype=np.float64)
        mode_stats[m] = {
            "n_seeds": n_seeds,
            "compute_mean_s": float(ct.mean()),
            "compute_median_s": float(np.median(ct)),
            "compute_std_s": float(ct.std(ddof=1)),
            "total_mean_s": float(tt.mean()),
            "total_median_s": float(np.median(tt)),
            "peak_vram_GiB": float(vr.max() / (1024**3)),
        }

    comparisons: dict[str, Any] = {}
    for cmp_mode in ("cuda_default", "cuda_fast_philox"):
        c_recs = sub["cpu_gsl"]
        g_recs = sub[cmp_mode]
        g_comp = {}
        for gkey in ("brightness_temp", "neutral_fraction", "spin_temperature", "sfrd_acg"):
            cv = np.array([r["globals_mean"][gkey] for r in c_recs], dtype=np.float64)
            gv = np.array([r["globals_mean"][gkey] for r in g_recs], dtype=np.float64)
            g_comp[gkey] = _paired_summary(cv, gv, rng)

        halo_comp = {}
        for hkey in ("halo_desc_z9p5", "halo_prog_z11p5"):
            halo_comp[hkey] = {
                "n_density_Mpc3": _paired_summary(
                    np.array([r[hkey]["n_density_Mpc3"] for r in c_recs], dtype=np.float64),
                    np.array([r[hkey]["n_density_Mpc3"] for r in g_recs], dtype=np.float64),
                    rng,
                ),
                "mass_density_Msun_Mpc3": _paired_summary(
                    np.array([r[hkey]["mass_density_Msun_Mpc3"] for r in c_recs], dtype=np.float64),
                    np.array([r[hkey]["mass_density_Msun_Mpc3"] for r in g_recs], dtype=np.float64),
                    rng,
                ),
            }
            # Binned HMF comparison for bins with >= 20 mean halos per box in CPU
            c_cnts = np.array([r[hkey]["hmf_counts"] for r in c_recs], dtype=np.float64)
            c_hmf = np.array([r[hkey]["hmf_dn_dlog10M"] for r in c_recs], dtype=np.float64)
            g_hmf = np.array([r[hkey]["hmf_dn_dlog10M"] for r in g_recs], dtype=np.float64)
            bins_cmp = {}
            for b in range(len(HMF_BIN_EDGES) - 1):
                if c_cnts[:, b].mean() >= 20.0:
                    lbl = f"[{HMF_BIN_EDGES[b]:.2f},{HMF_BIN_EDGES[b+1]:.2f})"
                    bins_cmp[lbl] = _paired_summary(c_hmf[:, b], g_hmf[:, b], rng)
            halo_comp[hkey]["hmf_bins_ge20"] = bins_cmp

        c_d2 = np.array([r["delta2"] for r in c_recs], dtype=np.float64)
        g_d2 = np.array([r["delta2"] for r in g_recs], dtype=np.float64)
        c_d2_m = c_d2.mean(axis=0)
        g_d2_m = g_d2.mean(axis=0)
        valid = k_win & np.isfinite(c_d2_m) & np.isfinite(g_d2_m) & (np.abs(c_d2_m) > 0)
        rel_ps = np.abs(g_d2_m[valid] - c_d2_m[valid]) / np.abs(c_d2_m[valid])
        comparisons[f"{cmp_mode}_vs_cpu_gsl"] = {
            "speedup_median_compute": float(
                mode_stats["cpu_gsl"]["compute_median_s"] / mode_stats[cmp_mode]["compute_median_s"]
            ),
            "globals": g_comp,
            "halos": halo_comp,
            "power_spectrum_k_0p1_1p0": {
                "k_bins": int(valid.sum()),
                "k_values": k_ref[valid].tolist(),
                "cpu_mean_delta2": c_d2_m[valid].tolist(),
                "gpu_mean_delta2": g_d2_m[valid].tolist(),
                "median_rel_mean_diff": float(np.median(rel_ps)),
                "max_rel_mean_diff": float(np.max(rel_ps)),
            },
        }
    return {"modes": mode_stats, "comparisons": comparisons}


def main() -> None:
    max_seeds = int(os.environ.get("P21_ENSEMBLE_SEEDS", "128"))
    out_dir = Path(os.environ.get("P21_ENSEMBLE_OUT_DIR", "reports/upstream-validation/ensemble"))
    out_dir.mkdir(parents=True, exist_ok=True)
    assert lib.p21_cuda_is_compiled() == 1 and lib.p21_cuda_is_available() == 1

    seeds = list(range(81033, 81033 + max_seeds))
    modes = [
        ("cpu_gsl", False, False),
        ("cuda_default", True, False),
        ("cuda_fast_philox", True, True),
    ]
    records: dict[str, list[dict[str, Any]]] = {m[0]: [] for m in modes}

    with tempfile.TemporaryDirectory(prefix="p21_chmf_ens_") as td:
        work_dir = Path(td)
        for idx, seed in enumerate(seeds, start=1):
            for mode_name, uc, fs in modes:
                rec = _run_one(
                    seed=seed, mode_name=mode_name, use_cuda=uc, fast_sampler=fs, work_dir=work_dir
                )
                records[mode_name].append(rec)
            if idx in (8, 32, 64, 128) or idx == max_seeds:
                summary = _summarize_prefix(records, idx)
                (out_dir / f"summary_n{idx}.json").write_text(json.dumps(summary, indent=2) + "\n")
                print(f"[ENSEMBLE checkpoint N={idx}] saved summary_n{idx}.json", flush=True)

    raw_payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "seeds": seeds,
        "hmf_bin_edges_log10": HMF_BIN_EDGES.tolist(),
        "records": records,
    }
    (out_dir / f"raw_{max_seeds}seed.json").write_text(json.dumps(raw_payload) + "\n")
    print(f"ENSEMBLE_DONE N={max_seeds} wrote {out_dir}")


if __name__ == "__main__":
    main()
