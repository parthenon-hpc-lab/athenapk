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
namespace {

using parthenon::solvers::SolverBase;

TaskStatus ClearPotential(Mesh *pmesh, const SolverBase &solver) {
  using namespace parthenon;
  // A zero squared norm can also result from underflow. Keep the guard against
  // handing BiCGSTAB a nonzero source whose norm has underflowed.
  int rhs_nonzero = 0;
  for (const auto &partition : pmesh->GetDefaultBlockPartitions()) {
    auto &md_rhs = pmesh->mesh_data.Get(solver.GetRHSContainerLabel(), partition);
    auto rhs = MakePackDescriptor<grav::phi>(md_rhs.get()).GetPack(md_rhs.get());
    const auto ib = md_rhs->GetBoundsI(IndexDomain::interior);
    const auto jb = md_rhs->GetBoundsJ(IndexDomain::interior);
    const auto kb = md_rhs->GetBoundsK(IndexDomain::interior);
    int partition_nonzero;
    par_reduce(
        loop_pattern_mdrange_tag, "SG::CheckZeroRHS", DevExecSpace(), 0,
        rhs.GetNBlocks() - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
        KOKKOS_LAMBDA(const int b, const int k, const int j, const int i, int &nonzero) {
          if (rhs(b, TopologicalElement::CC, grav::phi(), k, j, i) != 0.0) nonzero = 1;
        },
        Kokkos::Max<int>(partition_nonzero));
    rhs_nonzero = std::max(rhs_nonzero, partition_nonzero);
  }
#ifdef MPI_PARALLEL
  PARTHENON_MPI_CHECK(
      MPI_Allreduce(MPI_IN_PLACE, &rhs_nonzero, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD));
#endif
  PARTHENON_REQUIRE_THROWS(rhs_nonzero == 0,
                           "Self-gravity Poisson RHS is nonzero but its squared norm "
                           "is zero. Parthenon's BiCGSTAB requires a nonzero norm.");

  for (const auto &partition : pmesh->GetDefaultBlockPartitions()) {
    auto &md_phi = pmesh->mesh_data.Get(solver.GetSolutionContainerLabel(), partition);
    solvers::utils::SetToZero<grav::phi>(md_phi);
  }
  return TaskStatus::complete;
}

TaskStatus SolvePoisson(Mesh *pmesh, SolverBase &solver, Real rhs_norm_squared,
                        Real abs_tol, Real rel_tol) {
  using namespace parthenon;
  PARTHENON_REQUIRE_THROWS(std::isfinite(rhs_norm_squared),
                           "Self-gravity Poisson RHS has a non-finite squared norm.");
  if (rhs_norm_squared == 0.0) return ClearPotential(pmesh, solver);

  TaskCollection solve_tasks;
  const int num_partitions = pmesh->DefaultNumPartitions();
  auto &region = solve_tasks.AddRegion(num_partitions);
  for (int i = 0; i < num_partitions; ++i) {
    auto &tl = region[i];
    auto setup = solver.AddSetupTasks(tl, TaskID(0), i, pmesh);
    solver.AddTasks(tl, setup, i, pmesh);
  }
  // This task runs inside the hydro collection. Give the solver graph its own
  // pool so it cannot enqueue work on the pool already executing this task.
  Pool_t pool(pmesh->task_collection_timeout_in_seconds, 1);
  PARTHENON_REQUIRE_THROWS(solve_tasks.Execute(pool) == TaskListStatus::complete,
                           "Self-gravity Poisson solver tasks failed.");

  const Real initial = solver.GetInitialResidual();
  const Real residual = solver.GetFinalResidual();
  const Real tolerance = std::max(abs_tol, rel_tol * initial);
  if (!std::isfinite(initial) || !std::isfinite(residual) || !(residual < tolerance)) {
    std::ostringstream message;
    message << "Self-gravity Poisson solve failed to converge after "
            << solver.GetFinalIterations() << " BiCGSTAB iterations. Final RMS "
            << "residual = " << residual << ", required residual < " << tolerance
            << " (initial RMS residual = " << initial << ").";
    PARTHENON_THROW(message.str());
  }
  return TaskStatus::complete;
}

} // namespace

void AddSolvePoissonTasks(TaskCollection &tc, Mesh *pmesh) {
  using namespace parthenon;
  TaskID none(0);
  auto pkg = pmesh->packages.Get("self_gravity");
  auto psolver = pkg->Param<std::shared_ptr<SolverBase>>("solver_pointer");
  const Real abs_tol = pkg->Param<Real>("absolute_residual_tolerance");
  const Real rel_tol = pkg->Param<Real>("relative_residual_tolerance");
  const bool volume_weight = pkg->Param<bool>("volume_weight");
  auto rhs_norm_squared =
      pkg->Param<std::shared_ptr<AllReduce<Real>>>("rhs_norm_squared");

  const auto &partitions = pmesh->GetDefaultBlockPartitions();
  const int num_partitions = partitions.size();
  auto &region = tc.AddRegion(num_partitions);
  for (int i = 0; i < num_partitions; ++i) {
    auto &tl = region[i];

    auto &md = pmesh->mesh_data.Add("base", partitions[i]);
    auto &md_phi = pmesh->mesh_data.Add(psolver->GetSolutionContainerLabel(), md,
                                        psolver->GetFieldLabels());
    auto &md_rhs = pmesh->mesh_data.Add(psolver->GetRHSContainerLabel(), md,
                                        psolver->GetFieldLabels());

    // rhs = 4 pi G (rho - rho_mean) from the current conserved density.
    auto fill_rhs = tl.AddTask(none, FillPoissonRHS, md.get(), md_rhs.get());
    // Reduce the assembled source, including any problem mask, so every rank
    // makes the same decision about entering the solver.
    auto rhs_norm = solvers::utils::DotProduct<TypeList<grav::phi>>(
        fill_rhs, tl, rhs_norm_squared.get(), md_rhs, md_rhs, volume_weight);
    auto solve = tl.AddTask(TaskQualifier::once_per_region | TaskQualifier::local_sync,
                            rhs_norm, "Compute gravity potential",
                            [pmesh, psolver, rhs_norm_squared, abs_tol, rel_tol]() {
                              return SolvePoisson(pmesh, *psolver, rhs_norm_squared->val,
                                                  abs_tol, rel_tol);
                            });
    // The source kernels read neighboring cells, including ghosts, on both paths.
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
