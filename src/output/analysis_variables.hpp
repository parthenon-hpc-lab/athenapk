#ifndef OUTPUT_ANALYSIS_VARIABLES_HPP_
#define OUTPUT_ANALYSIS_VARIABLES_HPP_

//========================================================================================
// AthenaPK - a performance portable block structured AMR astrophysical MHD code.
// Copyright (c) 2021-2026, Athena-Parthenon Collaboration. All rights reserved.
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
// This file was made in part with generative AI

#include <functional>
#include <string>
#include <vector>

#include <parthenon/package.hpp>

#include "../main.hpp"

namespace AnalysisVariables {

// defining a bit of code that gets repeated too often;
#define ANALYSIS_CELL_FUNCTION                                                           \
  KOKKOS_LAMBDA(const parthenon::VariablePack<parthenon::Real> &prim,                    \
                const parthenon::Coordinates_t &coords, const int n, const int k,        \
                const int j, const int i, const Real gamma)                              \
      ->parthenon::Real

struct AnalysisVar {
  std::string label;
  int num_components;
  std::function<void(parthenon::MeshBlock *)> compute;
};

// A cell function returns one component: Real(prim, component, k, j, i)
template <typename CellFunction>
AnalysisVar MakeAnalysisVariable(const std::string &label, int num_components,
                                 CellFunction cell_function) {
  return {label, num_components,
          [label, num_components, cell_function](parthenon::MeshBlock *pmb) {
            auto hydro_pkg = pmb->packages.Get("Hydro");
            const auto gamma = hydro_pkg->Param<Real>("AdiabaticIndex");
            const auto coords = pmb->coords;

            auto &data = pmb->meshblock_data.Get();
            const auto prim = data->PackVariables(std::vector<std::string>{"prim"});
            const auto variable = data->PackVariables(std::vector<std::string>{label});
            const auto ib = pmb->cellbounds.GetBoundsI(parthenon::IndexDomain::interior);
            const auto jb = pmb->cellbounds.GetBoundsJ(parthenon::IndexDomain::interior);
            const auto kb = pmb->cellbounds.GetBoundsK(parthenon::IndexDomain::interior);
            pmb->par_for(
                "AnalysisVariables::" + label, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
                KOKKOS_LAMBDA(const int k, const int j, const int i) {
                  for (int n = 0; n < num_components; ++n) {
                    variable(n, k, j, i) = cell_function(prim, coords, n, k, j, i, gamma);
                  }
                });
          }};
}

// defining a function to calculate gradients;
// several of the example analysis variables need various gradients.
KOKKOS_INLINE_FUNCTION
Real calc_grad(const VariablePack<Real> &prim, const parthenon::Coordinates_t &coords,
               int k, int j, int i,
               int component, // which component? (eg. IV1 --> Vx)
               int axis) {    // in terms of what axis? (0 --> d/dx(V?))
  switch (axis) {
  case 0:
    return (prim(component, k, j, i + 1) - prim(component, k, j, i - 1)) /
           (coords.Xc<1>(i + 1) - coords.Xc<1>(i - 1));
  case 1:
    return (prim(component, k, j + 1, i) - prim(component, k, j - 1, i)) /
           (coords.Xc<2>(j + 1) - coords.Xc<2>(j - 1));
  case 2:
    return (prim(component, k + 1, j, i) - prim(component, k - 1, j, i)) /
           (coords.Xc<3>(k + 1) - coords.Xc<3>(k - 1));
  default:
    PARTHENON_THROW("Invalid axis supplied.");
  }
}

inline void RegisterAnalysisVariables(parthenon::StateDescriptor *pkg) {
  std::vector<AnalysisVar> analysis_variables;

  // ===================================================
  // Add new variables here. Each field gets its own pack, with components starting at 0.

  analysis_variables.push_back(MakeAnalysisVariable(
      "VelocityMagnitude", 1, ANALYSIS_CELL_FUNCTION {
        const auto V2 = (prim(IV1, k, j, i) * prim(IV1, k, j, i) +
                         prim(IV2, k, j, i) * prim(IV2, k, j, i) +
                         prim(IV3, k, j, i) * prim(IV3, k, j, i));

        return Kokkos::sqrt(V2);
      }));

  analysis_variables.push_back(MakeAnalysisVariable(
      "SonicMach", 1, ANALYSIS_CELL_FUNCTION {
        // obtain current velocity;
        const auto vel2 = (prim(IV1, k, j, i) * prim(IV1, k, j, i) +
                           prim(IV2, k, j, i) * prim(IV2, k, j, i) +
                           prim(IV3, k, j, i) * prim(IV3, k, j, i));

        const auto c_s = Kokkos::sqrt(gamma * prim(IPR, k, j, i) /
                                      prim(IDN, k, j, i)); // speed of sound

        return Kokkos::sqrt(vel2) / c_s;
      }));

  analysis_variables.push_back(MakeAnalysisVariable(
      "VorticityMagnitude", 1, ANALYSIS_CELL_FUNCTION {
        auto g1 = calc_grad(prim, coords, k, j, i, gamma, IV3, 1);
        auto g2 = calc_grad(prim, coords, k, j, i, gamma, IV2, 2);
        const auto Vx = g1 - g2;

        g1 = calc_grad(prim, coords, k, j, i, gamma, IV1, 2);
        g2 = calc_grad(prim, coords, k, j, i, gamma, IV3, 0);
        const auto Vy = g1 - g2;

        g1 = calc_grad(prim, coords, k, j, i, gamma, IV2, 0);
        g2 = calc_grad(prim, coords, k, j, i, gamma, IV1, 1);
        const auto Vz = g1 - g2;

        return Kokkos::sqrt(Vx * Vx + Vy * Vy + Vz * Vz);
      }));

  // ===================================================

  for (const auto &variable : analysis_variables) {
    parthenon::Metadata metadata({parthenon::Metadata::Cell, parthenon::Metadata::Derived,
                                  parthenon::Metadata::OneCopy},
                                 std::vector<int>{variable.num_components});
    pkg->AddField(variable.label, metadata);
  }
  pkg->AddParam("Analysis/analysis_variables", analysis_variables);
}

inline void CalculateAnalysisVariables(parthenon::MeshBlock *pmb) {
  const auto pkg = pmb->packages.Get("Hydro");
  const auto &variables =
      pkg->Param<std::vector<AnalysisVar>>("Analysis/analysis_variables");
  for (const auto &variable : variables) {
    variable.compute(pmb);
  }
}

} // namespace AnalysisVariables

#endif // OUTPUT_ANALYSIS_VARIABLES_HPP_
