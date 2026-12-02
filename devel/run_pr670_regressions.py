"""Quantitative diagnostic script for historical upstream PR #670 GPU failure scenarios."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from powerbox import get_power

import py21cmfast as p21
from py21cmfast.c_21cmfast import ffi, lib


def _get_stats() -> dict[str, int]:
    st = ffi.new("P21CudaStats *")
    lib.p21_cuda_get_stats(st)
    fields = (
        "compiled",
        "enabled",
        "ic_runs",
        "perturb_runs",
        "emissivity_runs",
        "radiation_setup_runs",
        "radiation_update_runs",
        "spin_temp_runs",
        "ionization_runs",
        "brightness_runs",
        "cufft_plan_hits",
        "cufft_plan_misses",
        "cufft_exec_r2c",
        "cufft_exec_c2r",
        "registry_hits",
        "registry_misses",
        "registry_invalidations",
    )
    return {k: int(getattr(st, k)) for k in fields}


def _extrema(y: np.ndarray) -> tuple[list[int], list[int]]:
    sc = np.diff(np.sign(np.diff(y)))
    return [int(i) for i in np.where(sc < 0)[0]], [int(i) for i in np.where(sc > 0)[0]]


def _rel_rms(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    denom = float(np.sqrt(np.mean(b64**2)))
    diff = float(np.sqrt(np.mean((a64 - b64) ** 2)))
    return diff / denom if denom > 0.0 else diff


def _make_inputs(
    *, source_model: str, minimize_memory: bool, dim: int, hii_dim: int, box_len: float
) -> p21.InputParameters:
    base = p21.InputParameters.from_template(
        ["park19", "tiny"], random_seed=1234
    ).with_logspaced_redshifts(zmin=5.5, zmax=35.0, step=1.08)
    extra: dict[str, Any] = {}
    if source_model == "CONST-ION-EFF":
        extra["HII_EFF_FACTOR"] = 30.0
    return base.evolve_input_structs(
        DIM=dim,
        HII_DIM=hii_dim,
        HIRES_TO_LOWRES_FACTOR=None,
        BOX_LEN=box_len,
        N_THREADS=4,
        SOURCE_MODEL=source_model,
        MINIMIZE_MEMORY=minimize_memory,
        USE_TS_FLUCT=True,
        Z_HEAT_MAX=35.0,
        R_BUBBLE_MAX=50.0,
        **extra,
    )


def _run_3d_case(
    *, source_model: str, minimize_memory: bool, dim: int, hii_dim: int, box_len: float, tmp_root: Path
) -> dict[str, Any]:
    inputs = _make_inputs(
        source_model=source_model,
        minimize_memory=minimize_memory,
        dim=dim,
        hii_dim=hii_dim,
        box_len=box_len,
    )
    lc_spec = p21.RectilinearLightconer.between_redshifts(
        min_redshift=6.0,
        max_redshift=25.0,
        quantities=("brightness_temp", "neutral_fraction", "spin_temperature"),
        resolution=inputs.simulation_options.cell_size,
    )

    out: dict[str, Any] = {"source_model": source_model, "minimize_memory": minimize_memory, "dim": dim, "hii_dim": hii_dim}
    runs: dict[str, Any] = {}
    for label, use_cuda in (("cpu", False), ("gpu", True)):
        lib.p21_cuda_registry_clear()
        lib.p21_cuda_reset_stats()
        with p21.config.use(USE_CUDA=use_cuda, direc=str(tmp_root / f"{source_model}_{dim}_{minimize_memory}_{label}")):
            ic = p21.compute_initial_conditions(inputs=inputs, regenerate=True, write=False)
            lc = p21.run_lightcone(
                inputs=inputs,
                initial_conditions=ic,
                lightconer=lc_spec,
                regenerate=True,
                write=False,
            )
            stats = _get_stats()
        runs[label] = {"ic": ic, "lc": lc, "stats": stats}

    c_ic, g_ic = runs["cpu"]["ic"], runs["gpu"]["ic"]
    c_lc, g_lc = runs["cpu"]["lc"], runs["gpu"]["lc"]

    lo_c = c_ic.lowres_density.ravel().astype(np.float64)
    lo_g = g_ic.lowres_density.ravel().astype(np.float64)
    c_t21 = np.asarray(c_lc.global_quantities["brightness_temp"], dtype=np.float64)
    g_t21 = np.asarray(g_lc.global_quantities["brightness_temp"], dtype=np.float64)
    c_max, c_min = _extrema(c_t21)
    g_max, g_min = _extrema(g_t21)

    ps_c = get_power(c_lc.lightcones["brightness_temp"], boxlength=c_lc.lightcone_dimensions, bins_upto_boxlen=True)
    ps_g = get_power(g_lc.lightcones["brightness_temp"], boxlength=g_lc.lightcone_dimensions, bins_upto_boxlen=True)
    valid = np.isfinite(ps_c.power) & np.isfinite(ps_g.power) & (np.abs(ps_c.power) > 1e-12)
    ps_rel = np.abs(ps_g.power[valid] - ps_c.power[valid]) / np.abs(ps_c.power[valid])

    nodes = [float(z) for z in c_lc.node_redshifts]
    out["gpu_cuda_stats"] = runs["gpu"]["stats"]
    out["cpu_cuda_stats"] = runs["cpu"]["stats"]
    out["lowres_density_corr"] = float(np.corrcoef(lo_c, lo_g)[0, 1])
    out["lowres_density_rel_rms"] = _rel_rms(lo_g, lo_c)
    out["global_t21_max_abs_mK"] = float(np.max(np.abs(g_t21 - c_t21)))
    out["global_t21_rel_rms"] = _rel_rms(g_t21, c_t21)
    out["global_t21_extrema"] = {
        "cpu_maxima_idx": c_max,
        "gpu_maxima_idx": g_max,
        "cpu_maxima_z": [nodes[i + 1] for i in c_max],
        "gpu_maxima_z": [nodes[i + 1] for i in g_max],
        "cpu_minima_idx": c_min,
        "gpu_minima_idx": g_min,
        "cpu_minima_z": [nodes[i + 1] for i in c_min],
        "gpu_minima_z": [nodes[i + 1] for i in g_min],
        "exact_match": (c_max == g_max and c_min == g_min),
    }
    out["global_xhi_max_abs"] = float(
        np.max(np.abs(g_lc.global_quantities["neutral_fraction"] - c_lc.global_quantities["neutral_fraction"]))
    )
    out["global_ts_max_abs_K"] = float(
        np.max(np.abs(g_lc.global_quantities["spin_temperature"] - c_lc.global_quantities["spin_temperature"]))
    )
    out["voxel_brightness_temp_rel_rms"] = _rel_rms(
        g_lc.lightcones["brightness_temp"], c_lc.lightcones["brightness_temp"]
    )
    out["voxel_neutral_fraction_rel_rms"] = _rel_rms(
        g_lc.lightcones["neutral_fraction"], c_lc.lightcones["neutral_fraction"]
    )
    out["voxel_spin_temperature_rel_rms"] = _rel_rms(
        g_lc.lightcones["spin_temperature"], c_lc.lightcones["spin_temperature"]
    )
    out["power_spectrum_max_rel_diff"] = float(np.max(ps_rel)) if ps_rel.size else 0.0
    out["power_spectrum_median_rel_diff"] = float(np.median(ps_rel)) if ps_rel.size else 0.0
    out["_g_t21"] = g_t21
    out["_c_t21"] = c_t21
    out["_g_vox"] = g_lc.lightcones["brightness_temp"]
    out["_c_vox"] = c_lc.lightcones["brightness_temp"]
    return out


def main() -> None:
    out_path = Path(
        os.environ.get(
            "P21_PR670_OUT",
            "reports/upstream-validation/regression/pr670_regressions.json",
        )
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    assert lib.p21_cuda_is_compiled() == 1 and lib.p21_cuda_is_available() == 1

    # 1. Exact v4.2 HII_DIM=1 global evolution fallback check
    hii1_checks: dict[str, Any] = {}
    for sm in ("E-INTEGRAL", "L-INTEGRAL"):
        inp_off = p21.InputParameters.from_template(["park19", "tiny"], random_seed=1234, MINIMIZE_MEMORY=False, SOURCE_MODEL=sm)
        inp_on = inp_off.evolve_input_structs(MINIMIZE_MEMORY=True)
        lib.p21_cuda_reset_stats()
        with p21.config.use(USE_CUDA=True):
            ge_off = p21.run_global_evolution(inputs=inp_off)
            ge_on = p21.run_global_evolution(inputs=inp_on)
            st = _get_stats()
        hii1_checks[sm] = {
            "max_abs_mK": float(np.max(np.abs(ge_off.quantities["brightness_temp"] - ge_on.quantities["brightness_temp"]))),
            "gpu_kernel_runs_total": sum(st[k] for k in ("ic_runs", "perturb_runs", "emissivity_runs", "radiation_update_runs", "spin_temp_runs", "ionization_runs", "brightness_runs")),
            "note": "HII_DIM=1 falls back to CPU by design",
        }

    # 2. True 3D GPU-dispatched regressions at 48/16 and 96/32
    cases_3d: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="p21_pr670_") as td:
        tmp_root = Path(td)
        for dim, hii_dim, box_len in ((48, 16, 150.0), (96, 32, 150.0)):
            tag = f"{dim}_{hii_dim}"
            e_off = _run_3d_case(source_model="E-INTEGRAL", minimize_memory=False, dim=dim, hii_dim=hii_dim, box_len=box_len, tmp_root=tmp_root)
            e_on = _run_3d_case(source_model="E-INTEGRAL", minimize_memory=True, dim=dim, hii_dim=hii_dim, box_len=box_len, tmp_root=tmp_root)
            c_off = _run_3d_case(source_model="CONST-ION-EFF", minimize_memory=False, dim=dim, hii_dim=hii_dim, box_len=box_len, tmp_root=tmp_root)

            minmem_summary = {
                "gpu_minmem_on_vs_off_global_t21_max_abs_mK": float(np.max(np.abs(e_on["_g_t21"] - e_off["_g_t21"]))),
                "cpu_minmem_on_vs_off_global_t21_max_abs_mK": float(np.max(np.abs(e_on["_c_t21"] - e_off["_c_t21"]))),
                "gpu_minmem_on_vs_off_voxel_t21_rel_rms": _rel_rms(e_on["_g_vox"], e_off["_g_vox"]),
            }

            for rec in (e_off, e_on, c_off):
                for k in ("_g_t21", "_c_t21", "_g_vox", "_c_vox"):
                    rec.pop(k, None)

            cases_3d[tag] = {
                "E-INTEGRAL_minmem_false": e_off,
                "E-INTEGRAL_minmem_true": e_on,
                "E-INTEGRAL_minimize_memory_delta": minmem_summary,
                "CONST-ION-EFF_minmem_false": c_off,
            }

    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "hii_dim_1_global_evolution": hii1_checks,
        "cases_3d_gpu_dispatched": cases_3d,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {out_path}")


if __name__ == "__main__":
    main()
