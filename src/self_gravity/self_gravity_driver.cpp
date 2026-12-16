//========================================================================================
// AthenaPK - a performance portable block structured AMR astrophysical MHD code.
// Copyright (c) 2026, Athena-Parthenon Collaboration. All rights reserved.
// Licensed under the BSD 3-Clause License (the "LICENSE").
//========================================================================================
// Adapted from Artemis, https://github.com/lanl/artemis
//========================================================================================
// (C) (or copyright) 2026. Triad National Security, LLC. All rights reserved.
//
// This program was produced under U.S. Government contract 89233218CNA000001 for Los
// Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC
// for the U.S. Department of Energy/National Nuclear Security Administration. All rights
// in the program are reserved by Triad National Security, LLC, and the U.S. Department
// of Energy/National Nuclear Security Administration. The Government is granted for
// itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide
// license in this material to reproduce, prepare derivative works, distribute copies to
// the public, perform publicly and display publicly, and to permit others to do so.
//========================================================================================
//! \file self_gravity_driver.cpp
//! \brief Task list of the self-gravity Poisson solve. Adapted from Artemis (LANL)
//!        and Parthenon's poisson_gmg example.

// C++ headers
#include <algorithm>
#include <cmath>
#include <memory>
#include <sstream>
#include <string>

// Parthenon headers
#include <parthenon/driver.hpp>
#include <parthenon/package.hpp>
#include <solvers/solver_base.hpp>
#include <solvers/solver_utils.hpp>
#include <utils/reductions.hpp>

// AthenaPK headers
#include "self_gravity.hpp"

namespace SelfGravity {

void AddSolvePoissonTasks(TaskCollection &tc, Mesh *pmesh) {
  using namespace parthenon;
  TaskID none(0);

  auto pkg = pmesh->packages.Get("self_gravity");
  auto psolver =
      pkg->Param<std::shared_ptr<parthenon::solvers::SolverBase>>("solver_pointer");
  const Real abs_tol = pkg->Param<Real>("absolute_residual_tolerance");
  const Real rel_tol = pkg->Param<Real>("relative_residual_tolerance");
  const bool volume_weight = pkg->Param<bool>("volume_weight");
  auto rhs_norm_squared =
      pkg->Param<std::shared_ptr<AllReduce<Real>>>("rhs_norm_squared");

  auto partitions = pmesh->GetDefaultBlockPartitions();
  const int num_partitions = partitions.size();
  TaskRegion &region = tc.AddRegion(num_partitions);
  for (int i = 0; i < num_partitions; ++i) {
    TaskList &tl = region[i];

    auto &md = pmesh->mesh_data.Add("base", partitions[i]);
    auto &md_phi = pmesh->mesh_data.Add(psolver->GetSolutionContainerLabel(), md,
                                        psolver->GetFieldLabels());
    auto &md_rhs = pmesh->mesh_data.Add(psolver->GetRHSContainerLabel(), md,
                                        psolver->GetFieldLabels());

    // rhs = 4 pi G (rho - rho_mean) from the current conserved density.
    auto fill_rhs = tl.AddTask(none, FillPoissonRHS, md.get(), md_rhs.get());
    // Temporary guard until Parthenon's BiCGSTAB handles a zero RHS. Reduce the
    // assembled source across ranks and partitions, including any problem mask.
    auto rhs_norm = solvers::utils::DotProduct<TypeList<grav::phi>>(
        fill_rhs, tl, rhs_norm_squared.get(), md_rhs, md_rhs, volume_weight);
    auto check_rhs = tl.AddTask(
        TaskQualifier::once_per_region | TaskQualifier::local_sync, rhs_norm,
        [rhs_norm_squared]() {
          const Real norm_squared = rhs_norm_squared->val;
          PARTHENON_REQUIRE_THROWS(
              std::isfinite(norm_squared) && norm_squared > 0.0,
              "Self-gravity Poisson RHS has a zero or non-finite squared norm. "
              "Parthenon's BiCGSTAB requires a finite, nonzero source norm.");
          return TaskStatus::complete;
        });

    auto setup = psolver->AddSetupTasks(tl, check_rhs, i, pmesh);
    auto solve = psolver->AddTasks(tl, setup, i, pmesh);
    auto check = tl.AddTask(
        TaskQualifier::once_per_region | TaskQualifier::local_sync, solve,
        [psolver, abs_tol, rel_tol]() {
          const Real initial = psolver->GetInitialResidual();
          const Real residual = psolver->GetFinalResidual();
          const Real tolerance = std::max(abs_tol, rel_tol * initial);
          if (!std::isfinite(initial) || !std::isfinite(residual) ||
              !(residual < tolerance)) {
            std::ostringstream message;
            message << "Self-gravity Poisson solve failed to converge after "
                    << psolver->GetFinalIterations() << " BiCGSTAB iterations. Final RMS "
                    << "residual = " << residual << ", required residual < " << tolerance
                    << " (initial RMS residual = " << initial << ").";
            PARTHENON_THROW(message.str());
          }
          return TaskStatus::complete;
        });

    // Communicate phi ghost cells after the solve: the source kernels read phi at i +- 1.
    auto bcs = parthenon::AddBoundaryExchangeTasks(check, tl, md_phi, pmesh->multilevel);

    // Keep the solution and its ghosts in base for the next stage and for output.
    tl.AddTask(bcs,
               TF(parthenon::solvers::utils::CopyData<parthenon::TypeList<grav::phi>>),
               md_phi, md);
  }
}

void AddStepStartTasks(TaskCollection &tc, Mesh *pmesh, bool initial_density_source) {
  using namespace parthenon;
  TaskID none(0);
  auto pkg = pmesh->packages.Get("self_gravity");

  // The final stage's solution remains valid unless the mesh or density changed.
  // The first step also covers restarts from checkpoints without gravity fields.
  if (!pkg->Param<bool>("stepped") || pmesh->modified || initial_density_source) {
    AddSolvePoissonTasks(tc, pmesh);
    pkg->UpdateParam("stepped", true);
  }
  if (pkg->Param<EnergyWork>("energy_work") != EnergyWork::time_centered) return;

  // g^(0): the energy source of every stage of this step needs it.
  const int num_partitions = pmesh->DefaultNumPartitions();
  TaskRegion &region = tc.AddRegion(num_partitions);
  for (int i = 0; i < num_partitions; ++i) {
    auto &md = pmesh->mesh_data.GetOrAdd("base", i);
    region[i].AddTask(
        none, TF(solvers::utils::between_fields::CopyData<grav::phi, grav::phi0>), md);
  }
}

} // namespace SelfGravity
