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

struct AnalysisVar {
  std::string label;
  int num_components;
  std::function<void(parthenon::MeshBlock *)> compute;
};

// A cell function returns one component: Real(prim, component, k, j, i)
template <typename CellFunction>
AnalysisVar MakeAnalysisVariable(const std::string &label, int num_components,
                                 CellFunction cell_function);

// defining a function to calculate gradients;
// several of the example analysis variables need various gradients.
KOKKOS_INLINE_FUNCTION
parthenon::Real calc_grad(const parthenon::VariablePack<parthenon::Real> &prim,
                          const parthenon::Coordinates_t &coords, int k, int j, int i,
                          int component, // which component? (eg. IV1 --> Vx)
                          int axis);     // in terms of what axis? (0 --> d/dx(V?))

void RegisterAnalysisVariables(parthenon::StateDescriptor *pkg);

void CalculateAnalysisVariables(parthenon::MeshBlock *pmb);

} // namespace AnalysisVariables

#endif // OUTPUT_ANALYSIS_VARIABLES_HPP_
