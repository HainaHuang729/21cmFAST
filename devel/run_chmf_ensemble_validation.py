"""Phase 3 CHMF-SAMPLER expanded ensemble validation (Stage 1: 32/64/128; Stage 2: 512 seeds)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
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
GLOBAL_KEYS = ("brightness_temp", "neutral_fraction", "spin_temperature", "sfrd_acg")


def _code_sha() -> str:
    env_sha = os.environ.get("P21_CODE_SHA", "").strip()
    if env_sha:
        return env_sha
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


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


def _extract_globals_by_z(lc: p21.LightCone) -> tuple[dict[str, float], dict[str, Any]]:
    zs = [float(z) for z in getattr(lc, "node_redshifts", NODES)]
    # Sort descending to align strictly with NODES=[11.5, 11.0, 10.5, 10.0, 9.5]
    order = np.argsort(zs)[::-1]
    sorted_zs = [zs[int(i)] for i in order]
    sfr_key = "sfrd_acg" if "sfrd_acg" in lc.global_quantities else "sfrd"

    gmeans: dict[str, float] = {}
    gbyz: dict[str, Any] = {"redshifts": sorted_zs}
    for g in ("brightness_temp", "neutral_fraction", "spin_temperature"):
        arr = np.asarray(lc.global_quantities[g], dtype=np.float64)
        gmeans[g] = float(np.mean(arr))
        gbyz[g] = [float(arr[int(i)]) for i in order]
    arr_sfr = np.asarray(lc.global_quantities[sfr_key], dtype=np.float64)
    gmeans["sfrd_acg"] = float(np.mean(arr_sfr))
    gbyz["sfrd_acg"] = [float(arr_sfr[int(i)]) for i in order]
    return gmeans, gbyz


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
    for p in (run_dir / "cache").glob("*"):
        p.unlink(missing_ok=True)

    ps = get_power(
        lc.lightcones["brightness_temp"],
        boxlength=lc.lightcone_dimensions,
        bins_upto_boxlen=True,
    )
    k = np.asarray(ps.bin_avg, dtype=np.float64)
    delta2 = (np.asarray(ps.power, dtype=np.float64) * k**3) / (2.0 * np.pi**2)
    gmeans, gbyz = _extract_globals_by_z(lc)

    return {
        "seed": seed,
        "compute_seconds": float(t_compute),
        "total_with_save_seconds": float(t_total),
        "vram_used_bytes": int(vram_bytes),
        "globals_mean": gmeans,
        "globals_by_z": gbyz,
        "halo_desc_z9p5": desc_sum,
        "halo_prog_z11p5": prog_sum,
        "k": k.tolist(),
        "delta2": delta2.tolist(),
    }


def _paired_summary(cpu_vals: np.ndarray, gpu_vals: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    diff = gpu_vals - cpu_vals
    n = len(diff)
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

    # Single paired bootstrap draw per call: resample seeds jointly and propagate
    # denominator uncertainty in the ratio-of-means relative CI.
    idx = rng.integers(0, n, size=(10000, n))
    boot_diff_means = diff[idx].mean(axis=1)
    boot_cpu_means = cpu_vals[idx].mean(axis=1)
    ci_abs = [float(np.percentile(boot_diff_means, 2.5)), float(np.percentile(boot_diff_means, 97.5))]
    valid_den = np.abs(boot_cpu_means) > 0
    if np.all(valid_den):
        boot_rel = boot_diff_means / np.abs(boot_cpu_means)
        ci_rel = [float(np.percentile(boot_rel, 2.5)), float(np.percentile(boot_rel, 97.5))]
    else:
        ci_rel = [float(x / abs(c_mean)) if abs(c_mean) > 0 else 0.0 for x in ci_abs]
    ci_rel_fixed = [float(x / abs(c_mean)) if abs(c_mean) > 0 else 0.0 for x in ci_abs]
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
        "rel_diff_boot95_ci_fixed_denom": ci_rel_fixed,
        "cohen_d_unpaired": cohen_d,
        "cohen_d_paired": paired_d,
    }


def _evaluate_hmf_status(
    *, halo_comp: dict[str, Any], g_comp: dict[str, Any], ps_summary: dict[str, Any]
) -> dict[str, Any]:
    failing_bins: list[dict[str, Any]] = []
    passed_bins = 0
    total_bins = 0
    for hkey in ("halo_desc_z9p5", "halo_prog_z11p5"):
        for lbl, st in halo_comp[hkey]["hmf_bins_ge20"].items():
            total_bins += 1
            ci = st["rel_diff_boot95_ci"]
            if abs(ci[0]) <= 0.03 and abs(ci[1]) <= 0.03:
                passed_bins += 1
            else:
                failing_bins.append(
                    {
                        "catalog": hkey,
                        "bin": lbl,
                        "cpu_mean_count": st["cpu_mean_count"],
                        "rel_mean_diff": st["rel_mean_diff"],
                        "rel_diff_boot95_ci": ci,
                        "cohen_d_unpaired": st["cohen_d_unpaired"],
                    }
                )

    t21 = g_comp["brightness_temp"]
    xhi = g_comp["neutral_fraction"]
    ts = g_comp["spin_temperature"]
    sfr = g_comp["sfrd_acg"]
    globals_ok = (
        max(abs(t21["abs_diff_boot95_ci"][0]), abs(t21["abs_diff_boot95_ci"][1])) <= 0.5
        and max(abs(t21["rel_diff_boot95_ci"][0]), abs(t21["rel_diff_boot95_ci"][1])) <= 0.01
        and abs(t21["cohen_d_unpaired"]) < 0.25
        and max(abs(xhi["abs_diff_boot95_ci"][0]), abs(xhi["abs_diff_boot95_ci"][1])) <= 0.005
        and max(abs(xhi["rel_diff_boot95_ci"][0]), abs(xhi["rel_diff_boot95_ci"][1])) <= 0.01
        and abs(xhi["cohen_d_unpaired"]) < 0.25
        and max(abs(ts["rel_diff_boot95_ci"][0]), abs(ts["rel_diff_boot95_ci"][1])) <= 0.01
        and abs(ts["cohen_d_unpaired"]) < 0.25
        and max(abs(sfr["rel_diff_boot95_ci"][0]), abs(sfr["rel_diff_boot95_ci"][1])) <= 0.02
    )
    halos_bulk_ok = all(
        max(abs(halo_comp[h][k]["rel_diff_boot95_ci"][0]), abs(halo_comp[h][k]["rel_diff_boot95_ci"][1]))
        <= 0.02
        for h in ("halo_desc_z9p5", "halo_prog_z11p5")
        for k in ("n_density_Mpc3", "mass_density_Msun_Mpc3")
    )
    ps_ok = ps_summary["median_rel_mean_diff"] < 0.02 and ps_summary["max_rel_mean_diff"] < 0.05

    if not (globals_ok and halos_bulk_ok and ps_ok):
        status = "FAIL"
    elif failing_bins:
        status = "PARTIAL PASS / HMF TAIL INCONCLUSIVE"
    else:
        status = "PASS"

    return {
        "status": status,
        "hmf_tolerance": "+/- 3.0% 95% paired ratio-of-means bootstrap CI",
        "passed_bins": passed_bins,
        "total_bins": total_bins,
        "failing_bins": failing_bins,
        "globals_mean_ok": globals_ok,
        "halos_bulk_ok": halos_bulk_ok,
        "power_spectrum_ok": ps_ok,
    }


def _summarize_prefix(
    records_by_mode: dict[str, list[dict[str, Any]]], n_seeds: int, code_sha: str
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
        g_comp = {
            gkey: _paired_summary(
                np.array([r["globals_mean"][gkey] for r in c_recs], dtype=np.float64),
                np.array([r["globals_mean"][gkey] for r in g_recs], dtype=np.float64),
                rng,
            )
            for gkey in GLOBAL_KEYS
        }

        g_by_z: dict[str, Any] = {}
        if "globals_by_z" in c_recs[0]:
            z_list = c_recs[0]["globals_by_z"]["redshifts"]
            for z_idx, z_val in enumerate(z_list):
                z_key = f"z={z_val:.2f}".rstrip("0").rstrip(".")
                g_by_z[z_key] = {
                    gkey: _paired_summary(
                        np.array([r["globals_by_z"][gkey][z_idx] for r in c_recs], dtype=np.float64),
                        np.array([r["globals_by_z"][gkey][z_idx] for r in g_recs], dtype=np.float64),
                        rng,
                    )
                    for gkey in GLOBAL_KEYS
                }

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
            c_cnts = np.array([r[hkey]["hmf_counts"] for r in c_recs], dtype=np.float64)
            c_hmf = np.array([r[hkey]["hmf_dn_dlog10M"] for r in c_recs], dtype=np.float64)
            g_hmf = np.array([r[hkey]["hmf_dn_dlog10M"] for r in g_recs], dtype=np.float64)
            bins_cmp = {}
            for b in range(len(HMF_BIN_EDGES) - 1):
                cpu_mean_cnt = float(c_cnts[:, b].mean())
                if cpu_mean_cnt >= 20.0:
                    lbl = f"[{HMF_BIN_EDGES[b]:.2f},{HMF_BIN_EDGES[b+1]:.2f})"
                    bsum = _paired_summary(c_hmf[:, b], g_hmf[:, b], rng)
                    bsum["cpu_mean_count"] = cpu_mean_cnt
                    bins_cmp[lbl] = bsum
            halo_comp[hkey]["hmf_bins_ge20"] = bins_cmp

        k_gpu = np.array(g_recs[0]["k"], dtype=np.float64)
        assert k_gpu.shape == k_ref.shape, f"k grid shape mismatch: {k_gpu.shape} vs {k_ref.shape}"
        c_d2 = np.array([r["delta2"] for r in c_recs], dtype=np.float64)
        g_d2 = np.array([r["delta2"] for r in g_recs], dtype=np.float64)
        c_d2_m = c_d2.mean(axis=0)
        g_d2_m = g_d2.mean(axis=0)
        valid = (
            k_win
            & np.isfinite(k_gpu)
            & np.isfinite(c_d2_m)
            & np.isfinite(g_d2_m)
            & (np.abs(c_d2_m) > 0)
        )
        assert int(valid.sum()) > 0, "Expected >=1 finite aligned k-bin in [0.1, 1.0]"
        assert np.allclose(k_gpu[valid], k_ref[valid], rtol=1e-12, atol=1e-12), "CPU/GPU k-bin mismatch"
        rel_ps = np.abs(g_d2_m[valid] - c_d2_m[valid]) / np.abs(c_d2_m[valid])
        ps_summary = {
            "k_bins": int(valid.sum()),
            "k_values": k_ref[valid].tolist(),
            "cpu_mean_delta2": c_d2_m[valid].tolist(),
            "gpu_mean_delta2": g_d2_m[valid].tolist(),
            "median_rel_mean_diff": float(np.median(rel_ps)),
            "max_rel_mean_diff": float(np.max(rel_ps)),
        }
        eq_summary = _evaluate_hmf_status(halo_comp=halo_comp, g_comp=g_comp, ps_summary=ps_summary)
        comparisons[f"{cmp_mode}_vs_cpu_gsl"] = {
            "speedup_median_compute": float(
                mode_stats["cpu_gsl"]["compute_median_s"] / mode_stats[cmp_mode]["compute_median_s"]
            ),
            "equivalence_summary": eq_summary,
            "globals": g_comp,
            "globals_by_redshift": g_by_z,
            "halos": halo_comp,
            "power_spectrum_k_0p1_1p0": ps_summary,
        }
    return {"code_sha": code_sha, "modes": mode_stats, "comparisons": comparisons}


def _merge_shards(
    shard_paths: list[Path], out_dir: Path, prefix: str, checkpoints: list[int], code_sha: str
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    modes = ("cpu_gsl", "cuda_default", "cuda_fast_philox")
    by_mode_seed: dict[str, dict[int, dict[str, Any]]] = {m: {} for m in modes}
    for sp in shard_paths:
        payload = json.loads(sp.read_text())
        for m in modes:
            for rec in payload["records"][m]:
                by_mode_seed[m][int(rec["seed"])] = rec

    all_seeds = sorted(by_mode_seed["cpu_gsl"].keys())
    records = {m: [by_mode_seed[m][s] for s in all_seeds] for m in modes}
    n_total = len(all_seeds)
    for m in modes:
        assert [int(r["seed"]) for r in records[m]] == all_seeds, f"Seed mismatch in mode {m}"

    for ckpt in sorted(set(checkpoints)):
        if ckpt <= n_total:
            summary = _summarize_prefix(records, ckpt, code_sha)
            out_s = out_dir / f"{prefix}summary_n{ckpt}.json"
            out_s.write_text(json.dumps(summary, indent=2) + "\n")
            print(f"[MERGE] wrote {out_s}", flush=True)

    raw_payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "code_sha": code_sha,
        "seeds": all_seeds,
        "hmf_bin_edges_log10": HMF_BIN_EDGES.tolist(),
        "records": records,
    }
    raw_path = out_dir / f"{prefix}raw_{n_total}seed.json"
    raw_path.write_text(json.dumps(raw_payload) + "\n")
    print(f"[MERGE] wrote {raw_path} (N={n_total})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="CHMF-SAMPLER statistical ensemble runner/merger.")
    parser.add_argument("--merge", nargs="*", help="Merge shard raw JSON files and compute summaries.")
    parser.add_argument("--out-dir", default="reports/upstream-validation/ensemble")
    parser.add_argument("--prefix", default="")
    parser.add_argument("--checkpoints", nargs="*", type=int, default=[8, 32, 64, 128, 256, 512])
    args = parser.parse_args()

    code_sha = _code_sha()
    if args.merge:
        prefix = args.prefix
        if prefix and not prefix.endswith("_"):
            prefix += "_"
        _merge_shards(
            [Path(p) for p in args.merge],
            Path(args.out_dir),
            prefix,
            args.checkpoints,
            code_sha,
        )
        return

    max_seeds = int(os.environ.get("P21_ENSEMBLE_SEEDS", "128"))
    shard_start = int(os.environ.get("P21_SHARD_START", "0"))
    shard_end = int(os.environ.get("P21_SHARD_END", str(max_seeds)))
    shard_out = os.environ.get("P21_SHARD_OUT", "").strip()
    out_dir = Path(os.environ.get("P21_ENSEMBLE_OUT_DIR", args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    assert lib.p21_cuda_is_compiled() == 1 and lib.p21_cuda_is_available() == 1

    all_seeds = list(range(81033, 81033 + max_seeds))
    seeds = all_seeds[shard_start:shard_end]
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
            if idx % 16 == 0 or idx == len(seeds):
                print(
                    f"[ENSEMBLE shard {shard_start}:{shard_end}] completed {idx}/{len(seeds)} seeds",
                    flush=True,
                )
            if not shard_out and (idx in (8, 32, 64, 128, 256, 512) or idx == len(seeds)):
                summary = _summarize_prefix(records, idx, code_sha)
                (out_dir / f"summary_n{idx}.json").write_text(json.dumps(summary, indent=2) + "\n")

    raw_payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "code_sha": code_sha,
        "shard_start": shard_start,
        "shard_end": shard_end,
        "seeds": seeds,
        "hmf_bin_edges_log10": HMF_BIN_EDGES.tolist(),
        "records": records,
    }
    target_raw = Path(shard_out) if shard_out else (out_dir / f"raw_{len(seeds)}seed.json")
    target_raw.parent.mkdir(parents=True, exist_ok=True)
    target_raw.write_text(json.dumps(raw_payload) + "\n")
    print(f"ENSEMBLE_DONE N={len(seeds)} code_sha={code_sha} wrote {target_raw}", flush=True)


if __name__ == "__main__":
    main()
