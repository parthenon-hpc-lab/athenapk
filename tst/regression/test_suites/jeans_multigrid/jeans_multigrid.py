# ========================================================================================
# AthenaPK - a performance portable block structured AMR MHD code
# Copyright (c) 2026, Athena Parthenon Collaboration. All rights reserved.
# Licensed under the 3-clause BSD License, see LICENSE file for details
# ========================================================================================

"""Check the periodic Poisson solve and gravity kick over two VL2 cycles."""

from pathlib import Path

import h5py
import numpy as np
import utils.test_case

_NX = 32
_CYCLES = 2
_AMPLITUDE = 0.01


class TestCase(utils.test_case.TestCaseAbs):
    def Prepare(self, parameters, step):
        parameters.driver_cmd_line_args = [
            f"parthenon/mesh/nx1={_NX}",
            "parthenon/meshblock/nx1=8",
            "parthenon/mesh/x2max=0.125",
            "parthenon/mesh/x3max=0.125",
            f"parthenon/time/nlim={_CYCLES}",
            "parthenon/time/dt_ceil=0.01",
            f"problem/jeans/amp={_AMPLITUDE}",
            # Gravity is the only force, so the density mode stays fixed.
            "hydro/riemann=none",
            "hydro/reconstruction=dc",
            "parthenon/output0/dt=-1",
            "parthenon/output1/dt=10",
        ]
        return parameters

    def Analyse(self, parameters):
        output = Path(parameters.output_path) / "parthenon.out1.final.phdf"
        with h5py.File(output, "r") as f:
            time = np.asarray(f["Info"].attrs["Time"]).item()
            cycle = np.asarray(f["Info"].attrs["NCycle"]).item()
            x = f["VolumeLocations/x"][:]
            density, vx = f["prim"][:, 0], f["prim"][:, 1]
            potential = f["grav_phi"][:].reshape(density.shape)

        assert cycle == _CYCLES and np.isfinite(time) and time > 0
        x = np.broadcast_to(x[:, None, None, :], density.shape)
        dx = 1.0 / _NX
        k = 2.0 * np.pi

        # A sine mode is an eigenfunction of the discrete Laplacian. With 4*pi*G=1,
        # mean-density subtraction leaves a Poisson source of amplitude _AMPLITUDE.
        laplacian_eigenvalue = (2.0 * np.sin(k * dx / 2.0) / dx) ** 2
        potential_amplitude = _AMPLITUDE / laplacian_eigenvalue
        expected_potential = -potential_amplitude * np.sin(k * x)

        # The momentum source takes the centered gradient, including across block
        # and rank boundaries. With the mode fixed, the resulting velocity grows as g*t.
        velocity_amplitude = time * potential_amplitude * np.sin(k * dx) / dx
        expected_vx = velocity_amplitude * np.cos(k * x)

        np.testing.assert_equal(
            density,
            1.0 + _AMPLITUDE * np.sin(k * x),
            err_msg="The density mode changed with hydrodynamic fluxes disabled",
        )
        np.testing.assert_allclose(
            potential - potential.mean(),
            expected_potential,
            rtol=0,
            atol=1e-10 * potential_amplitude,
            err_msg="The potential differs from the discrete Poisson solution",
        )
        np.testing.assert_allclose(
            vx,
            expected_vx,
            rtol=0,
            atol=1e-6 * velocity_amplitude,
            err_msg="The gas velocity differs from the expected gravity kick",
        )
        return True
