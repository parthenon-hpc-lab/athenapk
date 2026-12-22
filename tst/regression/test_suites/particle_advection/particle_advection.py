# ========================================================================================
# AthenaPK - a performance portable block structured AMR MHD code
# Copyright (c) 2025, Athena Parthenon Collaboration. All rights reserved.
# Licensed under the 3-clause BSD License, see LICENSE file for details
# ========================================================================================

import sys

import numpy as np
import utils.test_case

""" To prevent littering up imported folders with .pyc files or __pycache_ folder"""
sys.dont_write_bytecode = True

_VELOCITY = (1.5, 1.0, 0.75)
_FINAL_TIME = 4.0


def periodic_difference(actual, expected):
    # Each axis of the turbulence input is one box width long. The difference
    # between equivalent positions or displacements can therefore contain an
    # integer number of box widths. Round the difference to count those widths,
    # then subtract them to keep the signed residual in [-0.5, 0.5].
    # For example, an actual displacement of -0.79 and an expected one of 0.20
    # give a difference of -0.99. Removing the -1 box leaves an error of 0.01.
    difference = actual - expected
    return difference - np.rint(difference)


class TestCase(utils.test_case.TestCaseAbs):
    def Prepare(self, parameters, step):
        parameters.driver_cmd_line_args = [
            "parthenon/output1/dt=-1",
            "parthenon/output2/dt=-1",
            "parthenon/output3/dt=2.0",
            f"parthenon/time/tlim={_FINAL_TIME}",
            "parthenon/mesh/refinement=none",
            "parthenon/mesh/nx1=32",
            "parthenon/mesh/nx2=32",
            "parthenon/mesh/nx3=32",
            "parthenon/meshblock/nx1=32",
            "parthenon/meshblock/nx2=16",
            "parthenon/meshblock/nx3=8",
            "tracers/enabled=true",
            "tracers/advection_method=vinterp",
            "tracers/swarm_names=tracers",
            "tracers/initial_seed_method=random_per_block",
            "tracers/tracers_initial_num_tracers_per_cell=0.125",
            "tracers/tracers_injection_enabled=false",
            "tracers/tracers_removal_enabled=false",
            # Disable driving and set up homogeneous flow.
            "problem/turbulence/accel_rms=0.0",
            "problem/turbulence/v0=" + ",".join(str(v) for v in _VELOCITY),
        ]

        # run baseline (to the very end)
        if step == 1:
            parameters.driver_cmd_line_args.append("parthenon/output3/id=init")
        # restart
        elif step == 2:
            parameters.driver_cmd_line_args.append("parthenon/output3/id=cont")
            parameters.driver_cmd_line_args.append("-r")
            parameters.driver_cmd_line_args.append("parthenon.init.00001.rhdf")

        return parameters

    def Analyse(self, parameters):
        sys.path.insert(
            1,
            parameters.parthenon_path
            + "/scripts/python/packages/parthenon_tools/parthenon_tools",
        )

        try:
            import phdf
        except ModuleNotFoundError:
            print("Couldn't find module to compare Parthenon hdf5 files.")
            return False

        snapshots = {}
        for dump in ("init.00000", "init.00001", "init.final", "cont.final"):
            with phdf.phdf(f"{parameters.output_path}/parthenon.{dump}.rhdf") as data:
                tracers = data.GetSwarm("tracers")
                ids = tracers.id
                order = np.argsort(ids)
                positions = np.column_stack((tracers.x, tracers.y, tracers.z))
                snapshots[dump] = (float(data.Time), ids[order], positions[order])

        initial_time, initial_ids, initial_positions = snapshots["init.00000"]
        checkpoint_time = snapshots["init.00001"][0]
        assert initial_ids.size > 0, "No tracers in the initial dump"
        assert np.all(
            initial_ids[1:] != initial_ids[:-1]
        ), "Duplicate initial tracer IDs"
        assert initial_time < checkpoint_time < _FINAL_TIME
        for dump in ("init.00001", "init.final", "cont.final"):
            np.testing.assert_array_equal(
                snapshots[dump][1], initial_ids, err_msg=f"{dump}: tracer IDs changed"
            )

        # At the final time the expected displacement is a whole number of box
        # widths in every direction. Stationary tracers could pass that check.
        # Near the intermediate checkpoint at t=2, the expected z displacement
        # is about 1.5 box widths, so stationary tracers miss by about half a box.
        for dump in ("init.00001", "init.final"):
            time, _, positions = snapshots[dump]
            # Use the dump's recorded time because it can be written just after
            # the requested output time. The expected displacement counts all
            # crossings, while positions - initial_positions uses wrapped
            # coordinates. Compare the two modulo the box width.
            displacement = np.asarray(_VELOCITY) * (time - initial_time)
            error = periodic_difference(positions - initial_positions, displacement)
            np.testing.assert_allclose(
                error, 0.0, rtol=0, atol=1e-14, err_msg=f"{dump}: tracer displacement"
            )

        final_time, _, final_positions = snapshots["init.final"]
        restart_time, _, restart_positions = snapshots["cont.final"]
        assert final_time == restart_time == _FINAL_TIME
        np.testing.assert_array_equal(
            periodic_difference(restart_positions, final_positions),
            0.0,
            err_msg="Final tracer positions changed after restarting",
        )
        return True
