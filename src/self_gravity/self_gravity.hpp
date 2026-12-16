#ifndef SELF_GRAVITY_SELF_GRAVITY_HPP_
#define SELF_GRAVITY_SELF_GRAVITY_HPP_
//========================================================================================
// AthenaPK - a performance portable block structured AMR astrophysical MHD code.
// Copyright (c) 2026, Athena-Parthenon Collaboration. All rights reserved.
// Licensed under the BSD 3-Clause License (the "LICENSE").
//========================================================================================
// Ported from Artemis, https://github.com/lanl/artemis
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
//! \file self_gravity.hpp
//! \brief Interface of the self-gravity package (ported from Artemis, LANL).

// C++ headers
#include <functional>
#include <memory>
#include <string>
#include <utility>

// Parthenon headers
#include <parthenon/driver.hpp>
#include <parthenon/package.hpp>

using namespace parthenon::driver::prelude;
using namespace parthenon::package::prelude;

namespace SelfGravity {

// Field types, following the VARIABLE macro pattern of Parthenon's poisson_package.hpp.
// "grav_phi" and "grav_rhs" are the field names that appear in the output files.
#define SG_VARIABLE(ns, varname)                                                         \
  struct varname : public parthenon::variable_names::base_t<false> {                     \
    template <class... Ts>                                                               \
    KOKKOS_INLINE_FUNCTION varname(Ts &&...args)                                         \
        : parthenon::variable_names::base_t<false>(std::forward<Ts>(args)...) {}         \
    static std::string name() { return #ns "_" #varname; }                               \
  }

namespace grav {
SG_VARIABLE(grav, phi);  // latest Poisson solution
SG_VARIABLE(grav, rhs);  // 4 pi G (rho - rho_mean)
SG_VARIABLE(grav, phi0); // step-start potential for VL2
} // namespace grav

enum class EnergyWork { none, stage, time_centered };

// Package registration, called from Hydro::ProcessPackages.
std::shared_ptr<StateDescriptor> Initialize(ParameterInput *pin);

// Solve for grav_phi from the current conserved density and exchange its ghosts.
void AddSolvePoissonTasks(TaskCollection &tc, Mesh *pmesh);

// Rebuild the starting potential when the cache is invalid and save the potential
// of the step-start density for time-centered gravity work.
void AddStepStartTasks(TaskCollection &tc, Mesh *pmesh, bool initial_density_source);

// Problem-specific hook applied to grav_rhs once it has been assembled, e.g. to exclude
// part of the domain from the gravitating mass. nullptr (the default, set in main.cpp)
// leaves the right-hand side untouched.
using PoissonSourceMaskFun_t = std::function<void(MeshData<Real> *md)>;
extern PoissonSourceMaskFun_t ProblemPoissonSourceMask;

// Barotropic problems replace the stage energy in their unsplit source.
extern bool ProblemResetsEnergy;

// rhs = 4 pi G (rho - rho_mean) on the interior cells, from the conserved
// density. An explicit task rather than a FillDerived callback, so its ordering is fixed
// by the task graph and not by the hash order of the package dictionary.
TaskStatus FillPoissonRHS(MeshData<Real> *md, MeshData<Real> *md_solver_rhs);

// Momentum source from the start-of-stage density and cached potential.
TaskStatus ApplyGravityMomentum(MeshData<Real> *md, const Real beta_dt);

// Runge-Kutta methods use the stage-start acceleration. VL2 averages the step-start
// and new potentials.
TaskStatus ApplyGravityEnergy(MeshData<Real> *md, Real beta_dt, bool time_centered);

} // namespace SelfGravity

#endif // SELF_GRAVITY_SELF_GRAVITY_HPP_
