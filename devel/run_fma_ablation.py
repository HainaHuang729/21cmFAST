"""Phase 6 FMA ablation: compare --fmad=false vs --fmad=true against CPU baseline."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any
from unittest.mock import patch

import numpy as np
from powerbox import get_power

import py21cmfast as p21
from py21cmfast.drivers._global_initialization import (
    _GlobalInitManagerSingleton as manager,
)
from py21cmfast.lightconers import RectilinearLightconer

FIELDS = (
    "brightness_temp",
    "neutral_fraction",
    "xray_ionised_fraction",
    "kinetic_temp_neutral",
    "spin_temperature",
    "cumulative_recombinations",
)


def _extrema(y: np.ndarray) -> tuple[list[int], list[int]]:
    sc = np.diff(np.sign(np.diff(y)))
    return [int(i) for i in np.where(sc < 0)[0]], [int(i) for i in np.where(sc > 0)[0]]


def _rel_rms(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    denom = float(np.sqrt(np.mean(b64**2)))
    diff = float(np.sqrt(np.mean((a64 - b64) ** 2)))
    return diff / denom if denom > 0.0 else diff


def _worker_export(out_npz: str, use_cuda: bool, mode: str) -> None:
    """Run inside a specific PYTHONPATH build (build_cpu / build_cuda / build_cuda_fmad_true)."""
    with tempfile.TemporaryDirectory(prefix="p21_fma_") as td:
        wd = Path(td)
        res: dict[str, Any] = {}

        # 1. E-INTEGRAL 192/64 (43 nodes, 3 warm repeats if CUDA)
        from tests import produce_integration_test_data as official

        with patch.object(official, "SEED", 424242):
            inp192 = official.get_all_options_struct(
                6,
                lc=True,
                DIM=192,
                HII_DIM=64,
                BOX_LEN=200,
                N_THREADS=8,
                KEEP_3D_VELOCITIES=True,
                PERTURB_ON_HIGH_RES=True,
                SMOOTH_EVOLVED_DENSITY_FIELD=True,
                USE_TS_FLUCT=True,
                RECOMB_MODEL="inhomogeneous",
            )["inputs"]
        lc192_spec = RectilinearLightconer.between_redshifts(
            min_redshift=6,
            max_redshift=15,
            quantities=FIELDS,
            resolution=inp192.simulation_options.cell_size,
        )

        # Warmup once
        with p21.config.use(USE_CUDA=use_cuda, direc=str(wd / "w192")):
            ic192 = p21.compute_initial_conditions(inputs=inp192, regenerate=True, write=False)
            _ = p21.run_lightcone(inputs=inp192, initial_conditions=ic192, lightconer=lc192_spec, regenerate=True, write=False)
        manager.free()

        t192 = []
        lc192 = None
        for r in range(3 if use_cuda else 1):
            with p21.config.use(USE_CUDA=use_cuda, direc=str(wd / f"r192_{r}")):
                t0 = perf_counter()
                ic192 = p21.compute_initial_conditions(inputs=inp192, regenerate=True, write=False)
                lc192 = p21.run_lightcone(inputs=inp192, initial_conditions=ic192, lightconer=lc192_spec, regenerate=True, write=False)
                t192.append(perf_counter() - t0)
            manager.free()

        # 2. 3D global quantities + extrema for E-INTEGRAL and CONST-ION-EFF (48/16, z=35..5.5)
        extra_arrays: dict[str, np.ndarray] = {
            "e192_lowres_density": np.asarray(ic192.lowres_density, dtype=np.float32),
            "e192_bt_lc": np.asarray(lc192.lightcones["brightness_temp"], dtype=np.float32),
            "e192_xhi_lc": np.asarray(lc192.lightcones["neutral_fraction"], dtype=np.float32),
            "e192_ts_lc": np.asarray(lc192.lightcones["spin_temperature"], dtype=np.float32),
            "e192_glob_bt": np.asarray(lc192.global_quantities["brightness_temp"], dtype=np.float64),
            "e192_glob_xhi": np.asarray(lc192.global_quantities["neutral_fraction"], dtype=np.float64),
            "e192_glob_ts": np.asarray(lc192.global_quantities["spin_temperature"], dtype=np.float64),
            "e192_lc_dims": np.asarray(lc192.lightcone_dimensions, dtype=np.float64),
        }

        for sm in ("E-INTEGRAL", "CONST-ION-EFF"):
            base = p21.InputParameters.from_template(["park19", "tiny"], random_seed=1234).with_logspaced_redshifts(
                zmin=5.5, zmax=35.0, step=1.08
            )
            kw: dict[str, Any] = {}
            if sm == "CONST-ION-EFF":
                kw["HII_EFF_FACTOR"] = 30.0
            inp3d = base.evolve_input_structs(
                DIM=48, HII_DIM=16, HIRES_TO_LOWRES_FACTOR=None, BOX_LEN=150.0, N_THREADS=4, SOURCE_MODEL=sm,
                USE_TS_FLUCT=True, Z_HEAT_MAX=35.0, R_BUBBLE_MAX=50.0, **kw,
            )
            lcs3d = RectilinearLightconer.between_redshifts(
                min_redshift=6.0, max_redshift=25.0, quantities=("brightness_temp", "neutral_fraction", "spin_temperature"),
                resolution=inp3d.simulation_options.cell_size,
            )
            with p21.config.use(USE_CUDA=use_cuda, direc=str(wd / f"3d_{sm}")):
                ic3d = p21.compute_initial_conditions(inputs=inp3d, regenerate=True, write=False)
                lc3d = p21.run_lightcone(inputs=inp3d, initial_conditions=ic3d, lightconer=lcs3d, regenerate=True, write=False)
            key_p = sm.lower().replace("-", "_")
            extra_arrays[f"{key_p}_lowres_density"] = np.asarray(ic3d.lowres_density, dtype=np.float32)
            extra_arrays[f"{key_p}_glob_bt"] = np.asarray(lc3d.global_quantities["brightness_temp"], dtype=np.float64)
            extra_arrays[f"{key_p}_glob_xhi"] = np.asarray(lc3d.global_quantities["neutral_fraction"], dtype=np.float64)
            extra_arrays[f"{key_p}_glob_ts"] = np.asarray(lc3d.global_quantities["spin_temperature"], dtype=np.float64)
            extra_arrays[f"{key_p}_bt_lc"] = np.asarray(lc3d.lightcones["brightness_temp"], dtype=np.float32)
            extra_arrays[f"{key_p}_lc_dims"] = np.asarray(lc3d.lightcone_dimensions, dtype=np.float64)

        # 3. E-INTEGRAL 384/128 runtime (3 warm repeats if CUDA)
        base384 = p21.InputParameters(random_seed=424242).with_logspaced_redshifts(zmin=6.0, zmax=35.0, step=1.05)
        inp384 = p21.InputParameters(random_seed=424242, node_redshifts=list(base384.node_redshifts)).evolve_input_structs(
            DIM=384, HII_DIM=128, BOX_LEN=300.0, N_THREADS=8, Z_HEAT_MAX=35.0, ZPRIME_STEP_FACTOR=1.05,
            SOURCE_MODEL="E-INTEGRAL", USE_EXP_FILTER=False, CELL_RECOMB=False, USE_TS_FLUCT=True, USE_UPPER_STELLAR_TURNOVER=False,
            RECOMB_MODEL="inhomogeneous", R_BUBBLE_MAX=50.0,
        )
        lc384_spec = RectilinearLightconer.between_redshifts(
            min_redshift=6.0, max_redshift=30.0, quantities=FIELDS,
            resolution=inp384.simulation_options.cell_size, cosmo=inp384.cosmo_params.cosmo,
        )
        t384 = []
        if use_cuda:
            with p21.config.use(USE_CUDA=True, direc=str(wd / "w384")):
                _ = p21.run_lightcone(inputs=inp384, lightconer=lc384_spec, regenerate=True, write=False)
            manager.free()
            for r in range(3):
                with p21.config.use(USE_CUDA=True, direc=str(wd / f"r384_{r}")):
                    t0 = perf_counter()
                    lc384 = p21.run_lightcone(inputs=inp384, lightconer=lc384_spec, regenerate=True, write=False)
                    t384.append(perf_counter() - t0)
                manager.free()
            extra_arrays["e384_glob_bt"] = np.asarray(lc384.global_quantities["brightness_temp"], dtype=np.float64)
            extra_arrays["e384_glob_xhi"] = np.asarray(lc384.global_quantities["neutral_fraction"], dtype=np.float64)
            extra_arrays["e384_glob_ts"] = np.asarray(lc384.global_quantities["spin_temperature"], dtype=np.float64)
            extra_arrays["e384_bt_lc"] = np.asarray(lc384.lightcones["brightness_temp"], dtype=np.float32)
            extra_arrays["e384_lc_dims"] = np.asarray(lc384.lightcone_dimensions, dtype=np.float64)
        else:
            with p21.config.use(USE_CUDA=False, direc=str(wd / "cpu384")):
                t0 = perf_counter()
                lc384 = p21.run_lightcone(inputs=inp384, lightconer=lc384_spec, regenerate=True, write=False)
                t384.append(perf_counter() - t0)
            extra_arrays["e384_glob_bt"] = np.asarray(lc384.global_quantities["brightness_temp"], dtype=np.float64)
            extra_arrays["e384_glob_xhi"] = np.asarray(lc384.global_quantities["neutral_fraction"], dtype=np.float64)
            extra_arrays["e384_glob_ts"] = np.asarray(lc384.global_quantities["spin_temperature"], dtype=np.float64)
            extra_arrays["e384_bt_lc"] = np.asarray(lc384.lightcones["brightness_temp"], dtype=np.float32)
            extra_arrays["e384_lc_dims"] = np.asarray(lc384.lightcone_dimensions, dtype=np.float64)

        extra_arrays["times_192"] = np.asarray(t192, dtype=np.float64)
        extra_arrays["times_384"] = np.asarray(t384, dtype=np.float64)
        np.savez(out_npz, **extra_arrays)
        print(f"FMA_WORKER_DONE mode={mode} t192={t192} t384={t384}", flush=True)


def _compare_to_cpu(cpu_d: Any, gpu_d: Any) -> dict[str, Any]:
    res: dict[str, Any] = {
        "runtime_192_s": gpu_d["times_192"].tolist(),
        "runtime_192_median_s": float(np.median(gpu_d["times_192"])),
        "runtime_384_s": gpu_d["times_384"].tolist(),
        "runtime_384_median_s": float(np.median(gpu_d["times_384"])),
    }
    for prefix in ("e192", "e_integral", "const_ion_eff", "e384"):
        entry: dict[str, Any] = {}
        if f"{prefix}_lowres_density" in gpu_d:
            lo_c = cpu_d[f"{prefix}_lowres_density"].ravel().astype(np.float64)
            lo_g = gpu_d[f"{prefix}_lowres_density"].ravel().astype(np.float64)
            entry["lowres_density_corr"] = float(np.corrcoef(lo_c, lo_g)[0, 1])
            entry["lowres_density_rel_rms"] = _rel_rms(lo_g, lo_c)
        c_bt = cpu_d[f"{prefix}_glob_bt"]
        g_bt = gpu_d[f"{prefix}_glob_bt"]
        c_max, c_min = _extrema(c_bt)
        g_max, g_min = _extrema(g_bt)
        entry["global_t21_max_abs_mK"] = float(np.max(np.abs(g_bt - c_bt)))
        entry["global_t21_rel_rms"] = _rel_rms(g_bt, c_bt)
        entry["global_t21_extrema_match"] = (c_max == g_max and c_min == g_min)
        entry["global_t21_extrema_cpu"] = {"max": c_max, "min": c_min}
        entry["global_t21_extrema_gpu"] = {"max": g_max, "min": g_min}
        entry["global_xhi_max_abs"] = float(np.max(np.abs(gpu_d[f"{prefix}_glob_xhi"] - cpu_d[f"{prefix}_glob_xhi"])))
        entry["global_ts_max_abs_K"] = float(np.max(np.abs(gpu_d[f"{prefix}_glob_ts"] - cpu_d[f"{prefix}_glob_ts"])))
        entry["voxel_bt_rel_rms"] = _rel_rms(gpu_d[f"{prefix}_bt_lc"], cpu_d[f"{prefix}_bt_lc"])

        ps_c = get_power(cpu_d[f"{prefix}_bt_lc"], boxlength=tuple(cpu_d[f"{prefix}_lc_dims"]), bins_upto_boxlen=True)
        ps_g = get_power(gpu_d[f"{prefix}_bt_lc"], boxlength=tuple(gpu_d[f"{prefix}_lc_dims"]), bins_upto_boxlen=True)
        valid = np.isfinite(ps_c.power) & np.isfinite(ps_g.power) & (np.abs(ps_c.power) > 1e-12)
        ps_rel = np.abs(ps_g.power[valid] - ps_c.power[valid]) / np.abs(ps_c.power[valid])
        entry["ps_median_rel_diff"] = float(np.median(ps_rel))
        entry["ps_max_rel_diff"] = float(np.max(ps_rel))
        res[prefix] = entry
    return res


def main() -> None:
    if len(sys.argv) >= 4 and sys.argv[1] == "--worker":
        _worker_export(sys.argv[2], sys.argv[3] == "1", sys.argv[4])
        return

    base_dir = Path(os.environ.get("P21_BASE_DIR", "/home/user/hnhuang/upstream_validation_20261202"))
    out_path = Path(
        os.environ.get("P21_FMA_OUT", str(base_dir / "reports" / "fma_ablation" / "fma_ablation.json"))
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    with tempfile.TemporaryDirectory(prefix="p21_fma_top_") as td:
        td_p = Path(td)
        npz_cpu = td_p / "cpu.npz"
        npz_fmad_false = td_p / "fmad_false.npz"
        npz_fmad_true = td_p / "fmad_true.npz"

        for bdir, uc, npz, label in (
            (base_dir / "build_cpu", "0", npz_cpu, "cpu"),
            (base_dir / "build_cuda", "1", npz_fmad_false, "fmad_false"),
            (base_dir / "build_cuda_fmad_true", "1", npz_fmad_true, "fmad_true"),
        ):
            env = dict(os.environ)
            env["PYTHONPATH"] = f"{bdir / 'src'}:{bdir}"
            env["P21_USE_CUDA"] = uc
            subprocess.run([py, __file__, "--worker", str(npz), uc, label], env=env, check=True)

        cpu_d = np.load(npz_cpu)
        ff_d = np.load(npz_fmad_false)
        ft_d = np.load(npz_fmad_true)

        payload = {
            "generated_at": datetime.now(UTC).isoformat(),
            "fmad_false_vs_cpu": _compare_to_cpu(cpu_d, ff_d),
            "fmad_true_vs_cpu": _compare_to_cpu(cpu_d, ft_d),
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"FMA_ABLATION_DONE wrote {out_path}")


if __name__ == "__main__":
    main()
