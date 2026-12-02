"""Small representative GPU workload for CUDA compute-sanitizer checks."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

import py21cmfast as p21
from py21cmfast.c_21cmfast import ffi, lib
from py21cmfast.drivers._global_initialization import (
    _GlobalInitManagerSingleton as manager,
)
from py21cmfast.lightconers import RectilinearLightconer


def main() -> None:
    assert lib.p21_cuda_is_compiled() == 1 and lib.p21_cuda_is_available() == 1
    lib.p21_cuda_cleanup()
    lib.p21_cuda_reset_stats()

    with tempfile.TemporaryDirectory(prefix="p21_sanitizer_") as td:
        wd = Path(td)

        # 1. Eulerian IC + PerturbedField + lightcone w/ Ts + inhomogeneous recombinations
        inp_e = p21.InputParameters(
            random_seed=9101, node_redshifts=[11.0, 10.0, 9.0]
        ).evolve_input_structs(
            DIM=32,
            HII_DIM=16,
            BOX_LEN=150.0,
            N_THREADS=2,
            SOURCE_MODEL="E-INTEGRAL",
            USE_EXP_FILTER=False,
            CELL_RECOMB=True,
            USE_UPPER_STELLAR_TURNOVER=False,
            USE_TS_FLUCT=True,
            RECOMB_MODEL="inhomogeneous",
            R_BUBBLE_MAX=50.0,
            Z_HEAT_MAX=11.0,
        )
        lc_e = RectilinearLightconer.between_redshifts(
            min_redshift=9.1,
            max_redshift=10.9,
            quantities=("brightness_temp", "neutral_fraction", "spin_temperature"),
            resolution=inp_e.simulation_options.cell_size,
        )
        with p21.config.use(USE_CUDA=True, direc=str(wd / "e")):
            ic_e = p21.compute_initial_conditions(inputs=inp_e, regenerate=True, write=False)
            pt_e = p21.perturb_field(
                redshift=9.0, inputs=inp_e, initial_conditions=ic_e, regenerate=True, write=False
            )
            assert np.all(np.isfinite(pt_e.density))
            lc_res = p21.run_lightcone(
                inputs=inp_e, initial_conditions=ic_e, lightconer=lc_e, regenerate=True, write=False
            )
            assert np.all(np.isfinite(lc_res.lightcones["brightness_temp"]))
        manager.free()

        # 2. DEXM-ESF coeval
        inp_d = p21.InputParameters(random_seed=9102).evolve_input_structs(
            DIM=32,
            HII_DIM=16,
            BOX_LEN=150.0,
            N_THREADS=2,
            SOURCE_MODEL="DEXM-ESF",
            USE_EXP_FILTER=False,
            CELL_RECOMB=False,
            DEXM_OPTIMIZE=True,
            USE_TS_FLUCT=False,
            RECOMB_MODEL="none",
            R_BUBBLE_MAX=40.0,
        )
        with p21.config.use(USE_CUDA=True, direc=str(wd / "dexm")):
            cv_d = p21.run_coeval(inputs=inp_d, out_redshifts=[9.0], regenerate=True, write=False)[0]
            assert np.all(np.isfinite(cv_d.brightness_temp))
        manager.free()

        # 3. CHMF-SAMPLER with Philox GPU sampler
        inp_c = p21.InputParameters(
            random_seed=9103, node_redshifts=[11.0, 10.0, 9.5]
        ).evolve_input_structs(
            DIM=32,
            HII_DIM=16,
            BOX_LEN=48.0,
            N_THREADS=2,
            SOURCE_MODEL="CHMF-SAMPLER",
            SAMPLER_MIN_MASS=5e8,
            USE_TS_FLUCT=False,
            RECOMB_MODEL="none",
            R_BUBBLE_MAX=15.0,
        )
        with p21.config.use(USE_CUDA=True, CUDA_FAST_HALO_SAMPLER=True, direc=str(wd / "chmf")):
            cv_c = p21.run_coeval(inputs=inp_c, out_redshifts=[9.5], regenerate=True, write=False)[0]
            assert np.all(np.isfinite(cv_c.brightness_temp))
        manager.free()

    st = ffi.new("P21CudaStats *")
    lib.p21_cuda_get_stats(st)
    assert int(st.ic_runs) >= 3
    assert int(st.perturb_runs) >= 4
    assert int(st.ionization_runs) >= 3
    assert int(st.halo_sampler_runs) >= 1
    lib.p21_cuda_cleanup()
    print(
        f"SANITIZER_TARGET_OK ic={int(st.ic_runs)} ion={int(st.ionization_runs)} "
        f"sampler={int(st.halo_sampler_runs)}"
    )


if __name__ == "__main__":
    main()
