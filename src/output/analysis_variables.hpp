// Output-only fields computed from cell-centered primitive variables.
#ifndef OUTPUT_ANALYSIS_VARIABLES_HPP_
#define OUTPUT_ANALYSIS_VARIABLES_HPP_

#include <functional>
#include <string>
#include <vector>

#include <parthenon/package.hpp>

#include "../main.hpp"

namespace AnalysisVariables {

// defining a bit of code that gets repeated too often;
#define ANALYSIS_CELL_FUNCTION                                        \
KOKKOS_LAMBDA(const parthenon::VariablePack<parthenon::Real> &prim,   \
               const parthenon::Coordinates_t &coords,               \
               const int n, const int k, const int j, const int i,    \
               const Real gamma) -> parthenon::Real

// Type erasure happens on the host; the callback launches a concrete device kernel.
// Never capture a std::function or a AnalysisVar inside a KOKKOS_LAMBDA.
struct AnalysisVar {
  std::string label;
  int num_components;
  std::function<void(parthenon::MeshBlock *)> compute;
};

// A cell function returns one component: Real(prim, component, k, j, i).
// Use a KOKKOS_LAMBDA or a functor with KOKKOS_INLINE_FUNCTION operator().
// Captured parameters must be device-copyable values, not host pointers/references.
// These bounds include ghost cells, so cell functions must not use neighbor stencils.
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


//The next methods involve the gradients;
KOKKOS_INLINE_FUNCTION
Real calc_Vgrad(const VariablePack<Real> &prim, 
                const parthenon::Coordinates_t &coords, 
                const int k, const int j, const int i, Real gamma,
                const int target, const int intermsof) {

    switch(target) {
        case 0: // gradient of Vx
            switch(intermsof) {
                case 0: //in terms of x (dVxdx)
                    return (prim(IV1,k,j,i+1)-prim(IV1,k,j,i-1)) / (coords.Xc<1>(i+1)-coords.Xc<1>(i-1));
                case 1: //in terms of y (dVxdy)
                    return (prim(IV1,k,j+1,i)-prim(IV1,k,j-1,i)) / (coords.Xc<2>(j+1)-coords.Xc<2>(j-1));
                case 2: //in terms of z (dVxdz)
                    return (prim(IV1,k+1,j,i)-prim(IV1,k-1,j,i)) / (coords.Xc<3>(k+1)-coords.Xc<3>(k-1));
            }
        case 1: // gradient of Vy
            switch(intermsof) {
                case 0: //in terms of x (dVydx)
                    return (prim(IV2,k,j,i+1)-prim(IV2,k,j,i-1)) / (coords.Xc<1>(i+1)-coords.Xc<1>(i-1));
                case 1: //in terms of y (dVydy)
                    return (prim(IV2,k,j+1,i)-prim(IV2,k,j-1,i)) / (coords.Xc<2>(j+1)-coords.Xc<2>(j-1));
                case 2: //in terms of z (dVydz)
                    return (prim(IV2,k+1,j,i)-prim(IV2,k-1,j,i)) / (coords.Xc<3>(k+1)-coords.Xc<3>(k-1));
            }
        case 2: // gradient of Vz
            switch(intermsof) {
                case 0: //in terms of x (dVzdx)
                    return (prim(IV3,k,j,i+1)-prim(IV3,k,j,i-1)) / (coords.Xc<1>(i+1)-coords.Xc<1>(i-1));
                case 1: //in terms of y (dVzdy)
                    return (prim(IV3,k,j+1,i)-prim(IV3,k,j-1,i)) / (coords.Xc<2>(j+1)-coords.Xc<2>(j-1));
                case 2: //in terms of z (dVzdz)
                    return (prim(IV3,k+1,j,i)-prim(IV3,k-1,j,i)) / (coords.Xc<3>(k+1)-coords.Xc<3>(k-1));
            }
    }

    return 0.0;
}

KOKKOS_FUNCTION
Real calc_Bgrad(const VariablePack<Real> &prim, const parthenon::Coordinates_t &coords, const int k, const int j, const int i, Real gamma,
                const int target, const int intermsof) {

    switch(target) {
        case 0: // gradient of Bx
            switch(intermsof) {
                case 0: //in terms of x (dBxdx)
                    return (prim(IB1,k,j,i+1)-prim(IB1,k,j,i-1)) / (coords.Xc<1>(i+1)-coords.Xc<1>(i-1));
                case 1: //in terms of y (dBxdy)
                    return (prim(IB1,k,j+1,i)-prim(IB1,k,j-1,i)) / (coords.Xc<2>(j+1)-coords.Xc<2>(j-1));
                case 2: //in terms of z (dBxdz)
                    return (prim(IB1,k+1,j,i)-prim(IB1,k-1,j,i)) / (coords.Xc<3>(k+1)-coords.Xc<3>(k-1));
            }
        case 1: // gradient of By
            switch(intermsof) {
                case 0: //in terms of x (dBydx)
                    return (prim(IB2,k,j,i+1)-prim(IB2,k,j,i-1)) / (coords.Xc<1>(i+1)-coords.Xc<1>(i-1));
                case 1: //in terms of y (dBydy)
                    return (prim(IB2,k,j+1,i)-prim(IB2,k,j-1,i)) / (coords.Xc<2>(j+1)-coords.Xc<2>(j-1));
                case 2: //in terms of z (dBydz)
                    return (prim(IB2,k+1,j,i)-prim(IB2,k-1,j,i)) / (coords.Xc<3>(k+1)-coords.Xc<3>(k-1));
            }
        case 2: // gradient of Bz
            switch(intermsof) {
                case 0: //in terms of x (dBzdx)
                    return (prim(IB3,k,j,i+1)-prim(IB3,k,j,i-1)) / (coords.Xc<1>(i+1)-coords.Xc<1>(i-1));
                case 1: //in terms of y (dBzdy)
                    return (prim(IB3,k,j+1,i)-prim(IB3,k,j-1,i)) / (coords.Xc<2>(j+1)-coords.Xc<2>(j-1));
                case 2: //in terms of z (dBzdz)
                    return (prim(IB3,k+1,j,i)-prim(IB3,k-1,j,i)) / (coords.Xc<3>(k+1)-coords.Xc<3>(k-1));
            }
    }

    return 0.0;
}


inline void RegisterAnalysisVariables(parthenon::StateDescriptor *pkg) {
  std::vector<AnalysisVar> analysis_variables;

  // Add new fields here. Each field gets its own pack, with components starting at 0.

  //MagneticFieldMagnitude
  analysis_variables.push_back(MakeAnalysisVariable(
    "MagneticFieldMagnitude", 1,
    ANALYSIS_CELL_FUNCTION {
      const auto B2 = (prim(IB1, k, j, i) * prim(IB1, k, j, i) +
                      prim(IB2, k, j, i) * prim(IB2, k, j, i) +
                      prim(IB3, k, j, i) * prim(IB3, k, j, i));
      return Kokkos::sqrt(B2);
  }));

  analysis_variables.push_back(MakeAnalysisVariable(
    "VelocityMagnitude", 1,
    ANALYSIS_CELL_FUNCTION {
      const auto V2 = (prim(IV1, k, j, i) * prim(IV1, k, j, i) +
                      prim(IV2, k, j, i) * prim(IV2, k, j, i) +
                      prim(IV3, k, j, i) * prim(IV3, k, j, i));

      return Kokkos::sqrt(V2);
  }));

  analysis_variables.push_back(MakeAnalysisVariable(
    "SonicMach", 1,
    ANALYSIS_CELL_FUNCTION {
      //obtain current velocity;
      const auto vel2 = (prim(IV1, k, j, i) * prim(IV1, k, j, i) +
                          prim(IV2, k, j, i) * prim(IV2, k, j, i) +
                          prim(IV3, k, j, i) * prim(IV3, k, j, i));

      const auto c_s = Kokkos::sqrt(gamma * prim(IPR, k, j, i) /
                                      prim(IDN, k, j, i)); // speed of sound

      return Kokkos::sqrt(vel2) / c_s;
  }));

  analysis_variables.push_back(MakeAnalysisVariable(
    "AlfvenMach", 1,
    ANALYSIS_CELL_FUNCTION {
    //obtain current velocity;
    const auto vel2 = (prim(IV1, k, j, i) * prim(IV1, k, j, i) +
                        prim(IV2, k, j, i) * prim(IV2, k, j, i) +
                        prim(IV3, k, j, i) * prim(IV3, k, j, i));

    const auto B2 = (prim(IB1, k, j, i) * prim(IB1, k, j, i) +
                        prim(IB2, k, j, i) * prim(IB2, k, j, i) +
                        prim(IB3, k, j, i) * prim(IB3, k, j, i));
       

    const auto c_a = Kokkos::sqrt(B2 / prim(IDN, k, j, i)); // speed of sound

    return Kokkos::sqrt(vel2) / c_a;
  }));

  analysis_variables.push_back(MakeAnalysisVariable(
    "VorticityMagnitude", 1,
    ANALYSIS_CELL_FUNCTION {
    //dVydx, dVxdy
    auto g1 = calc_Vgrad(prim, coords, k, j, i, gamma, 2, 1);
    auto g2 = calc_Vgrad(prim, coords, k, j, i, gamma, 1, 2);
    const auto Vx = g1 - g2;

    g1 = calc_Vgrad(prim, coords, k, j, i, gamma, 0, 2);
    g2 = calc_Vgrad(prim, coords, k, j, i, gamma, 2, 0);
    const auto Vy = g1 - g2;

    g1 = calc_Vgrad(prim, coords, k, j, i, gamma, 1, 0); 
    g2 = calc_Vgrad(prim, coords, k, j, i, gamma, 0, 1);
    const auto Vz = g1 - g2;

    return Kokkos::sqrt(Vx*Vx + Vy*Vy + Vz*Vz);
  }));

  analysis_variables.push_back(MakeAnalysisVariable(
    "CurrentDensityMagnitude", 1,
    ANALYSIS_CELL_FUNCTION {
    //dBydx, dBxdy
    auto g1 = calc_Bgrad(prim, coords, k, j, i, gamma, 2, 1);
    auto g2 = calc_Bgrad(prim, coords, k, j, i, gamma, 1, 2);
    const auto Cx =  g1 - g2;

    g1 = calc_Bgrad(prim, coords, k, j, i, gamma, 0, 2);
    g2 = calc_Bgrad(prim, coords, k, j, i, gamma, 2, 0);
    const auto Cy =  g1 - g2;

    g1 = calc_Bgrad(prim, coords, k, j, i, gamma, 1, 0);
    g2 = calc_Bgrad(prim, coords, k, j, i, gamma, 0, 1);
    const auto Cz =  g1 - g2;

    return Kokkos::sqrt(Cx*Cx + Cy*Cy + Cz*Cz);
  }));

  analysis_variables.push_back(MakeAnalysisVariable(
    "MagneticCurvatureMagnitude", 1,
    ANALYSIS_CELL_FUNCTION {

    auto g1 = calc_Bgrad(prim,coords,k,j,i,gamma, 0, 0);
    auto g2 = calc_Bgrad(prim,coords,k,j,i,gamma, 0, 1);
    auto g3 = calc_Bgrad(prim,coords,k,j,i,gamma, 0, 2);

    const auto B2 = (prim(IB1, k, j, i) * prim(IB1, k, j, i) +
                        prim(IB2, k, j, i) * prim(IB2, k, j, i) +
                        prim(IB3, k, j, i) * prim(IB3, k, j, i));

    const auto Mx = (prim(IB1, k, j, i) * g1 + 
                     prim(IB2, k, j, i) * g2 + 
                     prim(IB3, k, j, i) * g3) / B2;

    g1 = calc_Bgrad(prim,coords,k,j,i,gamma, 1, 0);
    g2 = calc_Bgrad(prim,coords,k,j,i,gamma, 1, 1);
    g3 = calc_Bgrad(prim,coords,k,j,i,gamma, 1, 2);

    const auto My = (prim(IB1, k, j, i) * g1 + 
                     prim(IB2, k, j, i) * g2 + 
                     prim(IB3, k, j, i) * g3) / B2;

    g1 = calc_Bgrad(prim,coords,k,j,i,gamma, 2, 0);
    g2 = calc_Bgrad(prim,coords,k,j,i,gamma, 2, 1);
    g3 = calc_Bgrad(prim,coords,k,j,i,gamma, 2, 2);

    const auto Mz = (prim(IB1, k, j, i) * g1 + 
                     prim(IB2, k, j, i) * g2 + 
                     prim(IB3, k, j, i) * g3) / B2;

    return Kokkos::sqrt(Mx*Mx + My*My + Mz*Mz);

                     
  }));

  for (const auto &variable : analysis_variables) {
    parthenon::Metadata metadata(
        {parthenon::Metadata::Cell, parthenon::Metadata::Derived,
         parthenon::Metadata::OneCopy},
        std::vector<int>{variable.num_components});
    pkg->AddField(variable.label, metadata);
  }
  pkg->AddParam("Analysis/analysis_variables", analysis_variables);
}

inline void CalculateAnalysisVariables(parthenon::MeshBlock *pmb) {
  const auto pkg = pmb->packages.Get("Hydro");
  const auto &variables = pkg->Param<std::vector<AnalysisVar>>("Analysis/analysis_variables");
  for (const auto &variable : variables) {
    variable.compute(pmb);
  }
}

} // namespace AnalysisVariables

#endif // OUTPUT_ANALYSIS_VARIABLES_HPP_
