"""Verify real GPU kernel dispatch (no silent CPU fallback) across core test scenarios."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import py21cmfast as p21
from py21cmfast.c_21cmfast import ffi, lib
from py21cmfast.lightconers import RectilinearLightconer

FIELDS = (
    "compiled",
    "enabled",
    "device_id",
    "sm_count",
    "ic_runs",
    "perturb_runs",
    "emissivity_runs",
    "radiation_setup_runs",
    "radiation_update_runs",
    "spin_temp_runs",
    "ionization_runs",
    "brightness_runs",
    "halo_dexm_runs",
    "halo_sampler_runs",
    "halo_perturb_runs",
    "dndm_table_runs",
    "cufft_plan_hits",
    "cufft_plan_misses",
    "registry_hits",
    "registry_misses",
)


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


def _stats() -> dict[str, int]:
    st = ffi.new("P21CudaStats *")
    lib.p21_cuda_get_stats(st)
    return {k: int(getattr(st, k)) for k in FIELDS}


def main() -> None:
    out_path = Path(
        os.environ.get(
            "P21_DISPATCH_OUT",
            "reports/upstream-validation/regression/gpu_dispatch_audit_final.json",
        )
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    assert lib.p21_cuda_is_compiled() == 1 and lib.p21_cuda_is_available() == 1

    records: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="p21_dispatch_") as td:
        wd = Path(td)

        # 1. E-INTEGRAL 3D lightcone (cuda disabled vs enabled)
        inp_e = p21.InputParameters.from_template(
            ["park19", "tiny"], random_seed=1234
        ).with_logspaced_redshifts(zmin=5.5, zmax=35.0, step=1.08).evolve_input_structs(
            DIM=48, HII_DIM=16, HIRES_TO_LOWRES_FACTOR=None, BOX_LEN=150.0, N_THREADS=2,
            SOURCE_MODEL="E-INTEGRAL", USE_TS_FLUCT=True, Z_HEAT_MAX=35.0, R_BUBBLE_MAX=50.0,
        )
        lc_e = RectilinearLightconer.between_redshifts(
            min_redshift=6.0,
            max_redshift=25.0,
            quantities=("brightness_temp", "neutral_fraction", "spin_temperature"),
            resolution=inp_e.simulation_options.cell_size,
        )
        for uc_label, uc in (("cuda_disabled", False), ("cuda_enabled", True)):
            lib.p21_cuda_reset_stats()
            with p21.config.use(USE_CUDA=uc, direc=str(wd / f"e_{uc_label}")):
                _ = p21.run_lightcone(inputs=inp_e, lightconer=lc_e, regenerate=True, write=False)
                records[f"e_integral_48_16_{uc_label}"] = _stats()

        # 2. CHMF-SAMPLER + Philox
        inp_c = p21.InputParameters(
            random_seed=81033, node_redshifts=[11.0, 10.0, 9.5]
        ).evolve_input_structs(
            SOURCE_MODEL="CHMF-SAMPLER", DIM=48, HII_DIM=16, BOX_LEN=84.0, N_THREADS=2,
            USE_TS_FLUCT=True, RECOMB_MODEL="inhomogeneous", R_BUBBLE_MAX=50.0, Z_HEAT_MAX=11.0,
        )
        lc_c = RectilinearLightconer.between_redshifts(
            min_redshift=9.6,
            max_redshift=10.9,
            quantities=("brightness_temp", "neutral_fraction"),
            resolution=inp_c.simulation_options.cell_size,
        )
        lib.p21_cuda_reset_stats()
        with p21.config.use(USE_CUDA=True, CUDA_FAST_HALO_SAMPLER=True, direc=str(wd / "chmf")):
            _ = p21.run_lightcone(inputs=inp_c, lightconer=lc_c, regenerate=True, write=False)
            records["chmf_sampler_philox_48_16"] = _stats()

        # 3. DEXM-ESF
        inp_d = inp_c.evolve_input_structs(
            SOURCE_MODEL="DEXM-ESF", USE_TS_FLUCT=False, RECOMB_MODEL="none"
        )
        lib.p21_cuda_reset_stats()
        with p21.config.use(USE_CUDA=True, direc=str(wd / "dexm")):
            _ = p21.run_coeval(inputs=inp_d, out_redshifts=[9.5], regenerate=True, write=False)
            records["dexm_esf_48_16"] = _stats()

    assert records["e_integral_48_16_cuda_disabled"]["ic_runs"] == 0
    assert records["e_integral_48_16_cuda_enabled"]["ic_runs"] == 1
    assert records["e_integral_48_16_cuda_enabled"]["spin_temp_runs"] > 0
    assert records["e_integral_48_16_cuda_enabled"]["ionization_runs"] > 0
    assert records["chmf_sampler_philox_48_16"]["halo_sampler_runs"] > 0
    assert records["dexm_esf_48_16"]["halo_dexm_runs"] > 0

    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "code_sha": _code_sha(),
        "records": records,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"DISPATCH_AUDIT_OK code_sha={payload['code_sha']} wrote {out_path}")


if __name__ == "__main__":
    main()
