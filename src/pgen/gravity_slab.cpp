//========================================================================================
// AthenaPK - a performance portable block structured AMR MHD code.
// Copyright (c) 2026, Athena-Parthenon Collaboration. All rights reserved.
// Licensed under the BSD 3-Clause License (the "LICENSE").
//========================================================================================

#include <cmath>

#include <parthenon/package.hpp>

#include "../main.hpp"
#include "pgen.hpp"

namespace gravity_slab {

void ProblemGenerator(Mesh *mesh, ParameterInput *pin, MeshData<Real> *md) {
  const auto &hydro = mesh->packages.Get("Hydro");
  const auto &gravity = mesh->packages.Get("self_gravity");
  PARTHENON_REQUIRE_THROWS(hydro->Param<Fluid>("fluid") == Fluid::euler,
                           "The self-gravitating slab requires Euler hydrodynamics.");
  PARTHENON_REQUIRE_THROWS(gravity->Param<bool>("enabled") &&
                               gravity->Param<bool>("use_swindle"),
                           "The self-gravitating slab requires mean-subtracted gravity.");

  const Real rho0 = pin->GetOrAddReal("problem/gravity_slab", "rho0", 1.0);
  const Real amplitude = pin->GetOrAddReal("problem/gravity_slab", "amplitude", 0.1);
  const Real pressure0 = pin->GetOrAddReal("problem/gravity_slab", "pressure0", 0.1);
  const Real velocity = pin->GetOrAddReal("problem/gravity_slab", "velocity", 0.0);
  const Real xmin = mesh->mesh_size.xmin(parthenon::X1DIR);
  const Real wave_number = 2.0 * M_PI / (mesh->mesh_size.xmax(parthenon::X1DIR) - xmin);
  const Real phi_scale =
      gravity->Param<Real>("four_pi_G") * amplitude / (wave_number * wave_number);
  const Real gm1 = hydro->Param<Real>("AdiabaticIndex") - 1.0;
  PARTHENON_REQUIRE_THROWS(amplitude > 0.0 && rho0 > amplitude,
                           "The slab amplitude must lie between zero and rho0.");
  PARTHENON_REQUIRE_THROWS(pressure0 > phi_scale * (rho0 - 0.5 * amplitude),
                           "The slab pressure must be positive throughout the domain.");

  const auto &cons = md->PackVariables(std::vector<std::string>{"cons"});
  const auto ib = md->GetBoundsI(IndexDomain::interior);
  const auto jb = md->GetBoundsJ(IndexDomain::interior);
  const auto kb = md->GetBoundsK(IndexDomain::interior);

  // The pressure balances gravity exactly in the continuum. Average the conserved
  // fields over each cell so their volume integrals agree across refinement levels.
  parthenon::par_for(
      DEFAULT_LOOP_PATTERN, "gravity_slab::ProblemGenerator", parthenon::DevExecSpace(),
      0, md->NumBlocks() - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        const auto &coords = cons.GetCoords(b);
        const Real phase = wave_number * (coords.Xc<1>(i) - xmin);
        const Real half_width = 0.5 * wave_number * coords.Dxc<1>(i);
        const Real mean_cos = Kokkos::cos(phase) * Kokkos::sin(half_width) / half_width;
        const Real mean_cos_sq =
            0.5 * (1.0 + Kokkos::cos(2.0 * phase) * Kokkos::sin(2.0 * half_width) /
                             (2.0 * half_width));
        const Real rho = rho0 + amplitude * mean_cos;
        const Real pressure =
            pressure0 + phi_scale * (rho0 * mean_cos + 0.5 * amplitude * mean_cos_sq);
        cons(b, IDN, k, j, i) = rho;
        cons(b, IM1, k, j, i) = rho * velocity;
        cons(b, IM2, k, j, i) = 0.0;
        cons(b, IM3, k, j, i) = 0.0;
        cons(b, IEN, k, j, i) = pressure / gm1 + 0.5 * rho * velocity * velocity;
      });
}

} // namespace gravity_slab
