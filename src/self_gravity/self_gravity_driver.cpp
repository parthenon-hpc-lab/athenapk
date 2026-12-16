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
#include <memory>
#include <string>

// Parthenon headers
#include <parthenon/driver.hpp>
#include <parthenon/package.hpp>
#include <solvers/solver_base.hpp>
#include <solvers/solver_utils.hpp>

// AthenaPK headers
#include "self_gravity.hpp"

namespace SelfGravity {

void AddSolvePoissonTasks(TaskCollection &tc, Mesh *pmesh) {
  using namespace parthenon;
  TaskID none(0);

  auto pkg = pmesh->packages.Get("self_gravity");
  auto psolver =
      pkg->Param<std::shared_ptr<parthenon::solvers::SolverBase>>("solver_pointer");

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

    auto setup = psolver->AddSetupTasks(tl, fill_rhs, i, pmesh);
    auto solve = psolver->AddTasks(tl, setup, i, pmesh);

    // Communicate phi ghost cells after the solve: the source kernels read phi at i +- 1.
    auto bcs = parthenon::AddBoundaryExchangeTasks(solve, tl, md_phi, pmesh->multilevel);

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
