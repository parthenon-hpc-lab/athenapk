# ========================================================================================
# AthenaPK - a performance portable block structured AMR MHD code
# Copyright (c) 2026, Athena Parthenon Collaboration. All rights reserved.
# Licensed under the 3-clause BSD License, see LICENSE file for details
# ========================================================================================

"""Spatial convergence and boundary checks for the exact self-gravitating slab."""

from dataclasses import dataclass
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import utils.test_case

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_RESOLUTIONS = (32, 64, 128)
_PARITY_RESOLUTION = 64
_UNITS_FOUR_PI_G = 4 * np.pi * 6.67408e-8 * 1.5e6 * 3.0**2 / 2.0**3
_UNIT_ARGS = (
    "units/code_length_cgs=2.0",
    "units/code_mass_cgs=1.5e6",
    "units/code_time_cgs=3.0",
)
_SOLVER_LOG = b"# [0] v-cycle"


@dataclass(frozen=True)
class Configuration:
    integrator: str
    mesh: str = "uniform"
    packed: bool = True

    @property
    def resolutions(self):
        if not self.packed:
            return (_PARITY_RESOLUTION,)
        if self.mesh == "AMR":
            return _RESOLUTIONS[:2]
        return _RESOLUTIONS

    @property
    def name(self):
        if self.mesh == "AMR":
            return f"{self.integrator}_AMR_periodic"
        return f"{self.integrator}_{self.mesh}_{'packed' if self.packed else 'block'}"

    @property
    def label(self):
        if self.mesh == "AMR":
            return "VL2 AMR (periodic slab)"
        boundary = "packed" if self.packed else "per-block"
        return f"{self.integrator.upper()} {self.mesh} ({boundary})"


_CONFIGURATIONS = (
    Configuration("vl2"),
    Configuration("rk2"),
    Configuration("rk3"),
    Configuration("vl2", packed=False),
    Configuration("vl2", "SMR"),
    Configuration("vl2", "SMR", packed=False),
    Configuration("vl2", "AMR"),
)


@dataclass(frozen=True)
class Run:
    name: str
    nx: int
    args: tuple

    @property
    def basename(self):
        return f"slab_{self.name}"


def convergence_run(config, nx):
    args = [
        f"parthenon/time/integrator={config.integrator}",
        f"self_gravity/packed_bc={str(config.packed).lower()}",
    ]
    if config.mesh == "SMR":
        args += [
            "parthenon/mesh/refinement=static",
            "parthenon/static_refinement0/level=1",
            "parthenon/static_refinement0/x1min=0.001",
            "parthenon/static_refinement0/x1max=0.249",
            "parthenon/static_refinement0/x2min=0.001",
            "parthenon/static_refinement0/x2max=0.124",
            "parthenon/static_refinement0/x3min=0.001",
            "parthenon/static_refinement0/x3max=0.124",
        ]
    elif config.mesh == "AMR":
        args += [
            "parthenon/mesh/refinement=adaptive",
            "parthenon/mesh/numlevel=2",
            "parthenon/mesh/ix1_bc=periodic",
            "parthenon/mesh/ox1_bc=periodic",
            "self_gravity/ix1_bc=default",
            "self_gravity/ox1_bc=default",
            "problem/gravity_slab/velocity=1.0",
            "refinement/type=maxdensity",
            "refinement/maxdensity_refine_above=1.075",
            "refinement/maxdensity_deref_below=1.06",
            "parthenon/time/tlim=0.35",
            "self_gravity/multigrid_solver_params/print_per_step=true",
        ]
    return Run(f"{config.name}_{nx}", nx, tuple(args))


_RUNS = tuple(
    convergence_run(config, nx)
    for config in _CONFIGURATIONS
    for nx in config.resolutions
) + (
    Run(
        "units",
        32,
        _UNIT_ARGS
        + (
            "parthenon/time/nlim=1",
            "parthenon/time/integrator=rk3",
            "hydro/dfloor=0.98",
        ),
    ),
    Run(
        "matching",
        32,
        _UNIT_ARGS
        + (
            "parthenon/time/nlim=1",
            f"self_gravity/four_pi_G={_UNITS_FOUR_PI_G * (1.0 + 1e-7):.17g}",
        ),
    ),
    Run("explicit", 32, ("parthenon/time/nlim=1", "self_gravity/four_pi_G=2")),
    Run(
        "mismatch",
        32,
        _UNIT_ARGS + ("parthenon/time/nlim=1", "self_gravity/four_pi_G=1"),
    ),
    Run(
        "checkpoint",
        32,
        (
            "parthenon/time/nlim=1",
            "parthenon/output1/file_type=rst",
            "parthenon/output1/dn=1",
            "self_gravity/multigrid_solver_params/print_per_step=true",
        ),
    ),
    Run(
        "resumed",
        32,
        (
            "parthenon/time/nlim=-1",
            "-r",
            "slab_checkpoint.out1.final.rhdf",
        ),
    ),
)


def read_output(output, run, dump="final"):
    with h5py.File(output / f"{run.basename}.out0.{dump}.phdf", "r") as f:
        info = f["Info"].attrs
        ng = int(np.asarray(info["NGhost"]).item())
        assert np.asarray(info["IncludesGhost"]).item() == 1
        length = {
            axis: np.diff(f[f"Locations/{axis}"][:, ng:-ng], axis=-1) for axis in "xyz"
        }
        xfaces = f["Locations/x"][:, ng:-ng]
        x = 0.5 * (xfaces[:, 1:] + xfaces[:, :-1])
        volume = (
            length["x"][:, None, None, :]
            * length["y"][:, None, :, None]
            * length["z"][:, :, None, None]
        )
        interior = (slice(None),) + (slice(ng, -ng),) * 3
        cons = f["cons"][:]
        phi = f["grav.phi"][:].reshape(cons[:, 0].shape)
        rhs = f["grav.rhs"][:].reshape(cons[:, 0].shape)
        stop = phi.shape[-1] - ng
        gravity = (
            phi[:, ng:-ng, ng:-ng, ng - 1 : stop - 1]
            - phi[:, ng:-ng, ng:-ng, ng + 1 : stop + 1]
        ) / (2.0 * length["x"][:, None, None, :])
        return {
            "cons": cons[:, :, ng:-ng, ng:-ng, ng:-ng],
            "phi": phi[interior],
            "rhs": rhs[interior],
            "gravity": gravity,
            "x": x[:, None, None, :],
            "dx": length["x"][:, None, None, :],
            "volume": volume,
            "time": np.asarray(info["Time"]).item(),
            "cycle": np.asarray(info["NCycle"]).item(),
            "levels": f["Levels"][:],
            "locations": f["LogicalLocations"][:],
        }


def volume_average(values, data):
    return np.sum(values * data["volume"]) / np.sum(data["volume"])


def slab_errors(data, velocity):
    # Parameters from the regression input, with 4 pi G = 1 and Lx = 1.
    rho0, amplitude, pressure0, gamma = 1.0, 0.1, 0.1, 5.0 / 3.0
    k = 2.0 * np.pi
    phi_scale = amplitude / k**2
    phase = k * (data["x"] - velocity * data["time"])
    sinc = np.sinc(data["dx"])
    mean_cos = np.cos(phase) * sinc
    mean_cos_sq = 0.5 * (1.0 + np.cos(2.0 * phase) * np.sinc(2.0 * data["dx"]))
    rho = rho0 + amplitude * mean_cos
    phi = phi_scale * (1.0 - mean_cos)
    gravity = -phi_scale * k * np.sin(phase) * sinc
    pressure = pressure0 + phi_scale * (rho0 * mean_cos + 0.5 * amplitude * mean_cos_sq)
    energy = pressure / (gamma - 1.0) + 0.5 * rho * velocity**2
    phi_error = data["phi"] - phi
    if velocity:
        # Periodicity leaves the constant part of the potential undetermined.
        phi_error -= volume_average(phi_error, data)
    return np.array(
        [
            volume_average(np.abs(data["cons"][:, 0] - rho), data),
            volume_average(np.abs(data["cons"][:, 1] - velocity * rho), data),
            volume_average(np.abs(phi_error), data),
            volume_average(np.abs(data["gravity"] - gravity), data),
            volume_average(np.abs(data["cons"][:, 4] - energy), data),
        ]
    )


def plot_errors(output, errors):
    fig, axes = plt.subplots(3, 2, figsize=(10, 9))
    fields = (
        "Density",
        "x momentum density",
        "Potential",
        "x acceleration",
        "Gas energy density",
    )
    colors = ("C0", "C1", "C2", "C0", "C3", "C3", "C4")
    markers = ("o", "s", "^", "x", "D", "+", "v")
    nx = np.asarray(_RESOLUTIONS)
    for i, (ax, field) in enumerate(zip(axes.flat, fields)):
        for config, color, marker in zip(_CONFIGURATIONS, colors, markers):
            ax.loglog(
                config.resolutions,
                errors[config][:, i],
                color=color,
                marker=marker,
                linestyle="-" if config.packed else "None",
                markerfacecolor="none",
                label=config.label,
            )
        reference = errors[_CONFIGURATIONS[0]][0, i] * (nx[0] / nx) ** 2
        ax.loglog(nx, reference, "k:", label=r"$N_x^{-2}$")
        ax.set_title(field)
        ax.set_xlabel("Root cells along x")
        ax.set_ylabel(r"Volume-weighted $L_1$ error")
        ax.set_xticks(nx, labels=nx)
        ax.tick_params(axis="x", which="minor", labelbottom=False)
        ax.grid(True, which="both", alpha=0.25)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes[-1, -1].axis("off")
    axes[-1, -1].legend(handles, labels, loc="center")
    fig.tight_layout()
    fig.savefig(output / "convergence.png", dpi=150)
    plt.close(fig)


class TestCase(utils.test_case.TestCaseAbs):
    def __init__(self):
        self.mismatch_rejected = False

    def Prepare(self, parameters, step):
        self.run = _RUNS[step - 1]
        parameters.driver_cmd_line_args = [
            f"parthenon/job/problem_id={self.run.basename}",
            f"parthenon/mesh/nx1={self.run.nx}",
            *self.run.args,
        ]
        return parameters

    def ErrorOnNonZeroReturnCode(self, parameters, returncode):
        self.mismatch_rejected = self.run.name == "mismatch"
        return not self.mismatch_rejected

    def Analyse(self, parameters):
        output = Path(parameters.output_path)
        logs = {run.name: log for run, log in zip(_RUNS, parameters.stdouts)}
        fields = {}
        errors = {}
        for config in _CONFIGURATIONS:
            rows = []
            velocity = 1.0 if config.mesh == "AMR" else 0.0
            for nx in config.resolutions:
                run = convergence_run(config, nx)
                data = read_output(output, run)
                fields[config, nx] = data
                rows.append(slab_errors(data, velocity))
            errors[config] = np.asarray(rows)
        plot_errors(output, errors)

        for config, rows in errors.items():
            assert np.all(np.isfinite(rows)), config.label
            expected_time = 0.35 if config.mesh == "AMR" else 0.2
            final_times = [fields[config, nx]["time"] for nx in config.resolutions]
            np.testing.assert_allclose(final_times, expected_time)
            rates = np.log2(rows[:-1] / rows[1:])
            print(f"{config.label}\nL1 errors: {rows}\npairwise orders: {rates}")
            if rates.size:
                # The adaptive runs sample changing coarse-fine interfaces.
                minimum_order = 1.5 if config.mesh == "AMR" else 1.7
                assert np.all(rates.mean(axis=0) >= minimum_order), config.label

        for mesh in ("uniform", "SMR"):
            packed = Configuration("vl2", mesh)
            per_block = Configuration("vl2", mesh, packed=False)
            a = fields[packed, _PARITY_RESOLUTION]
            b = fields[per_block, _PARITY_RESOLUTION]
            for field in ("locations", "levels", "cons", "phi", "gravity"):
                np.testing.assert_allclose(a[field], b[field], rtol=1e-9, atol=1e-10)
        smr = Configuration("vl2", "SMR")
        for nx in smr.resolutions:
            assert np.ptp(fields[smr, nx]["levels"]) == 1
        amr = Configuration("vl2", "AMR")
        for nx in amr.resolutions:
            run = convergence_run(amr, nx)
            initial = read_output(output, run, "00000")
            final = fields[amr, nx]
            assert np.ptp(final["levels"]) == 1
            initial_blocks = set(zip(initial["levels"], *initial["locations"].T))
            final_blocks = set(zip(final["levels"], *final["locations"].T))
            assert initial_blocks != final_blocks
            assert logs[run.name].count(_SOLVER_LOG) > 1 + 2 * final["cycle"]
        runs = {run.name: run for run in _RUNS}
        for name, four_pi_g in (
            ("units", _UNITS_FOUR_PI_G),
            ("matching", _UNITS_FOUR_PI_G),
            ("explicit", 2.0),
        ):
            data = read_output(output, runs[name])
            rho = data["cons"][:, 0]
            if name == "units":
                np.testing.assert_allclose(rho.min(), 0.98)
            rhs = four_pi_g * (rho - volume_average(rho, data))
            np.testing.assert_allclose(data["rhs"], rhs, rtol=1e-12, atol=1e-13)
        assert self.mismatch_rejected
        assert b"disagrees with 4*pi*G derived from <units>" in logs["mismatch"]

        with h5py.File(output / "slab_checkpoint.out1.final.rhdf", "r") as f:
            assert "grav.phi" not in f and "grav.phi_prev" not in f
        resumed = read_output(output, runs["resumed"])
        continuous = fields[Configuration("vl2"), 32]
        for field in ("cons", "phi"):
            np.testing.assert_allclose(
                resumed[field], continuous[field], rtol=1e-9, atol=1e-11
            )
        assert logs["checkpoint"].count(_SOLVER_LOG) == 3
        assert logs["resumed"].count(_SOLVER_LOG) == 1 + 2 * (resumed["cycle"] - 1)
        return True
