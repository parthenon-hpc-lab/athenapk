# ========================================================================================
# AthenaPK - a performance portable block structured AMR MHD code
# Copyright (c) 2020-2021, Athena Parthenon Collaboration. All rights reserved.
# Licensed under the 3-clause BSD License, see LICENSE file for details
# ========================================================================================
# (C) (or copyright) 2020. Triad National Security, LLC. All rights reserved.
#
# This program was produced under U.S. Government contract 89233218CNA000001 for Los
# Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC
# for the U.S. Department of Energy/National Nuclear Security Administration. All rights
# in the program are reserved by Triad National Security, LLC, and the U.S. Department
# of Energy/National Nuclear Security Administration. The Government is granted for
# itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide
# license in this material to reproduce, prepare derivative works, distribute copies to
# the public, perform publicly and display publicly, and to permit others to do so.
# ========================================================================================

# Modules
import math
import numpy as np
import matplotlib

matplotlib.use("agg")
import matplotlib.pylab as plt
import sys
import os
import utils.test_case

""" To prevent littering up imported folders with .pyc files or __pycache_ folder"""
sys.dont_write_bytecode = True

# if this is updated make sure to update the assert statements for the number of MPI ranks, too
lin_res = [16, 32, 64, 128]  # resolution for linear convergence
method_cfgs = [
    {"integrator": "rk1", "recon": "dc"},
    {"integrator": "rk1", "recon": "dc", "riemann": "llf"},
    {"integrator": "vl2", "recon": "plm"},
    {"integrator": "vl2", "recon": "weno3"},
    {"integrator": "rk2", "recon": "plm"},
    {"integrator": "rk2", "recon": "ppm"},
    {"integrator": "rk2", "recon": "weno3"},
    {"integrator": "rk2", "recon": "limo3"},
    {"integrator": "rk3", "recon": "ppm"},
    {"integrator": "rk3", "recon": "weno3"},
    {"integrator": "rk3", "recon": "limo3"},
    {"integrator": "rk3", "recon": "wenoz"},
]


class TestCase(utils.test_case.TestCaseAbs):
    def Prepare(self, parameters, step):
        """
        Any preprocessing that is needed before the drive is run can be done in
        this method

        This includes preparing files or any other pre processing steps that
        need to be implemented.  The method also provides access to the
        parameters object which controls which parameters are being used to run
        the driver.

        It is possible to append arguments to the driver_cmd_line_args if it is
        desired to  override the parthenon input file. Each element in the list
        is simply a string of the form '<block>/<field>=<value>', where the
        contents of the string are exactly what one would type on the command
        line run running a parthenon driver.

        As an example if the following block was uncommented it would overwrite
        any of the parameters that were specified in the parthenon input file
        parameters.driver_cmd_line_args = ['output1/file_type=vtk',
                'output1/variable=cons',
                'output1/dt=0.4',
                'time/tlim=0.4',
                'mesh/nx1=400']
        """

        n_res = len(lin_res)
        n_meth = len(method_cfgs)
        # make sure we can evenly distribute the MeshBlock sizes
        err_msg = "Num ranks must be multiples of 2 for convergence test."
        assert parameters.num_ranks == 1 or parameters.num_ranks % 2 == 0, err_msg
        # ensure a minimum block size of 4
        assert (
            lin_res[0] / parameters.num_ranks >= 4
        ), "Use <= 8 ranks for convergence test."

        res = lin_res[(step - 1) % n_res]
        method_cfg = method_cfgs[(step - 1) // n_res]
        integrator = method_cfg["integrator"]
        recon = method_cfg["recon"]
        if "riemann" in method_cfg.keys():
            riemann = method_cfg["riemann"]
        else:
            riemann = "hlle"

        # ensure that nx1 is <= 128 when using scratch (V100 limit on test system)
        mb_nx1 = (2 * res) // parameters.num_ranks
        while mb_nx1 > 128:
            mb_nx1 //= 2

        parameters.driver_cmd_line_args = [
            "job/problem_id=linear_wave_mhd",
            "parthenon/mesh/nx1=%d" % (2 * res),
            "parthenon/meshblock/nx1=%d" % mb_nx1,
            "parthenon/mesh/nx2=%d" % res,
            "parthenon/meshblock/nx2=%d" % res,
            "parthenon/mesh/nx3=%d" % res,
            "parthenon/meshblock/nx3=%d" % res,
            "parthenon/mesh/nghost=%d"
            % (3 if (recon == "ppm" or recon == "wenoz") else 2),
            "parthenon/time/integrator=%s" % integrator,
            "hydro/reconstruction=%s" % recon,
            "hydro/riemann=%s" % riemann,
            "hydro/fluid=glmmhd",
        ]

        return parameters

    def Analyse(self, parameters):
        """
        Analyze the output and determine if the test passes.

        This function is called after the driver has been executed. It is
        responsible for reading whatever data it needs and making a judgment
        about whether or not the test passes. It takes no inputs. Output should
        be True (test passes) or False (test fails).

        The parameters that are passed in provide the paths to relevant
        locations and commands. Of particular importance is the path to the
        output folder. All files from a drivers run should appear in and output
        folder located in
        parthenon/tst/regression/test_suites/test_name/output.

        It is possible in this function to read any of the output files such as
        hdf5 output and compare them to expected quantities.

        """

        n_res = len(lin_res)
        expected_rows = n_res * len(method_cfgs)
        error_file = os.path.join(parameters.output_path, "linearwave-errors.dat")
        try:
            with open(error_file) as f:
                columns = f.readline().lstrip("#").split()
                data = np.loadtxt(f, ndmin=2)
        except (OSError, ValueError) as err:
            print(f"Could not read {error_file}: {err}")
            return False

        # Both wave generators write this file. Only the MHD output includes B errors.
        if not {"Nx1", "RMS-L1-Error", "B1c_L1", "B2c_L1", "B3c_L1"}.issubset(columns):
            print("Expected linear_wave_mhd output with magnetic-field errors")
            return False
        if data.shape != (expected_rows, len(columns)):
            print(
                f"Expected {expected_rows} rows of {len(columns)} errors, got {data.shape}"
            )
            return False

        resolutions = data[:, columns.index("Nx1")]
        expected_resolutions = np.tile(2 * np.asarray(lin_res), len(method_cfgs))
        if not np.array_equal(resolutions, expected_resolutions):
            print("Unexpected resolution sequence in MHD linear-wave errors")
            return False

        errors = data[:, columns.index("RMS-L1-Error")]
        if not np.all(np.isfinite(errors) & (errors > 0)):
            print("Expected positive, finite MHD linear-wave errors")
            return False

        # The centered curl used to initialize B introduces a second-order error.
        # Bound the total error for the finest RK3/WENO-Z/HLLE run.
        max_finest_error = 1e-9
        analyze_status = errors[-1] <= max_finest_error
        if not analyze_status:
            print(
                f"Finest RK3/WENO-Z/HLLE error {errors[-1]:.6e} exceeds {max_finest_error:.1e}"
            )

        markers = "ov^<>sp*hDXd+|x"
        for i, cfg in enumerate(method_cfgs):
            cases = slice(i * n_res, (i + 1) * n_res)
            nx = resolutions[cases]
            method_errors = errors[cases]
            # Use the two finest meshes to estimate the asymptotic order.
            rate = (
                math.log(method_errors[-2]) - math.log(method_errors[-1])
            ) / math.log(nx[-1] / nx[-2])
            # The first-order methods are still approaching order one on these
            # meshes. The centered curl used to initialize B limits higher-order
            # methods to second order.
            minimum_rate = 0.85 if cfg["integrator"] == "rk1" else 1.95
            method = (
                f'{cfg["integrator"].upper()} {cfg["recon"].upper()} '
                f'{cfg.get("riemann", "hlle").upper()}'
            )
            if rate < minimum_rate:
                print(
                    f"{method}: convergence rate {rate:.6f} is below {minimum_rate:g} "
                    f"between Nx1={nx[-2]:g} and Nx1={nx[-1]:g}"
                )
                analyze_status = False

            plt.plot(
                nx,
                method_errors,
                marker=markers[i],
                label=f"{method} (p={rate:#.2g})",
            )

        plt.plot([32, 512], [7e-7, 7e-7 / (512 / 32)], "--", label="first order")
        plt.plot(
            [32, 512], [1.7e-7, 1.7e-7 / (512 / 32) ** 2], "--", label="second order"
        )
        plt.plot(
            [32, 512], [3.7e-8, 3.7e-8 / (512 / 32) ** 2], "--", label="second order"
        )

        plt.ylim(2e-10, 5e-6)

        plt.legend(bbox_to_anchor=(1, 1), loc="upper left")
        plt.xscale("log")
        plt.yscale("log")
        plt.ylabel("RMS L1 error")
        plt.xlabel("Linear resolution")
        plt.savefig(
            os.path.join(parameters.output_path, "mhd-linearwave-errors.png"),
            bbox_inches="tight",
        )

        return analyze_status
