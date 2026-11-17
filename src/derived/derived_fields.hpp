// Output-only fields computed from cell-centered primitive variables.
#ifndef DERIVED_DERIVED_FIELDS_HPP_
#define DERIVED_DERIVED_FIELDS_HPP_

#include <functional>
#include <string>
#include <vector>

#include <parthenon/package.hpp>

#include "../main.hpp"

namespace DerivedFields {

// I am profoundly lazy :)
#define DERIVED_CELL_FUNCTION                                        \
KOKKOS_LAMBDA(const parthenon::VariablePack<parthenon::Real> &prim,   \
               const parthenon::Coordinates_t &coords,               \
               const int n, const int k, const int j, const int i,    \
               const Real gamma) -> parthenon::Real

// Type erasure happens on the host; the callback launches a concrete device kernel.
// Never capture a std::function or a DerivedFieldVar inside a KOKKOS_LAMBDA.
struct DerivedFieldVar {
  std::string label;
  int num_components;
  std::function<void(parthenon::MeshBlock *)> compute;
};
using FieldList = std::vector<DerivedFieldVar>;

// A cell function returns one component: Real(prim, component, k, j, i).
// Use a KOKKOS_LAMBDA or a functor with KOKKOS_INLINE_FUNCTION operator().
// Captured parameters must be device-copyable values, not host pointers/references.
// These bounds include ghost cells, so cell functions must not use neighbor stencils.
template <typename CellFunction>
DerivedFieldVar MakeDerivedField(const std::string &label, int num_components,
                                CellFunction cell_function) {

                                  
  return {label, num_components,
          [label, num_components, cell_function](parthenon::MeshBlock *pmb) {
            auto hydro_pkg = pmb->packages.Get("Hydro");
            const auto gamma = hydro_pkg->Param<Real>("AdiabaticIndex");
            const auto coords = pmb->coords;

            auto &data = pmb->meshblock_data.Get();
            const auto prim = data->PackVariables(std::vector<std::string>{"prim"});
            const auto derived = data->PackVariables(std::vector<std::string>{label});
            const auto ib = pmb->cellbounds.GetBoundsI(parthenon::IndexDomain::interior);
            const auto jb = pmb->cellbounds.GetBoundsJ(parthenon::IndexDomain::interior);
            const auto kb = pmb->cellbounds.GetBoundsK(parthenon::IndexDomain::interior);
            pmb->par_for(
                "DerivedFields::" + label, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
                KOKKOS_LAMBDA(const int k, const int j, const int i) {
                  for (int n = 0; n < num_components; ++n) {
                    derived(n, k, j, i) = cell_function(prim, coords, n, k, j, i, gamma);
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


inline void RegisterDerivedFields(parthenon::StateDescriptor *pkg) {
  FieldList derived_fields;

  // Add new fields here. Each field gets its own pack, with components starting at 0.

  derived_fields.push_back(MakeDerivedField(
    "LnDensity", 1,
    DERIVED_CELL_FUNCTION {
      return Kokkos::log(prim(IDN, k, j, i));
  }));

  //MagneticFieldMagnitude
  derived_fields.push_back(MakeDerivedField(
    "MagneticFieldMagnitude", 1,
    DERIVED_CELL_FUNCTION {
      const auto B2 = (prim(IB1, k, j, i) * prim(IB1, k, j, i) +
                      prim(IB2, k, j, i) * prim(IB2, k, j, i) +
                      prim(IB3, k, j, i) * prim(IB3, k, j, i));
      return Kokkos::sqrt(B2);
  }));

  derived_fields.push_back(MakeDerivedField(
    "MagneticFieldMagnitudeSquared", 1,
    DERIVED_CELL_FUNCTION {
      const auto B2 = (prim(IB1, k, j, i) * prim(IB1, k, j, i) +
                      prim(IB2, k, j, i) * prim(IB2, k, j, i) +
                      prim(IB3, k, j, i) * prim(IB3, k, j, i));
      return B2;
  }));

  derived_fields.push_back(MakeDerivedField(
    "VelocityMagnitude", 1,
    DERIVED_CELL_FUNCTION {
      const auto V2 = (prim(IV1, k, j, i) * prim(IV1, k, j, i) +
                      prim(IV2, k, j, i) * prim(IV2, k, j, i) +
                      prim(IV3, k, j, i) * prim(IV3, k, j, i));

      return Kokkos::sqrt(V2);
  }));

  derived_fields.push_back(MakeDerivedField(
    "KineticEnergy", 1,
    DERIVED_CELL_FUNCTION {
    const auto V2 = (prim(IV1, k, j, i) * prim(IV1, k, j, i) +
                     prim(IV2, k, j, i) * prim(IV2, k, j, i) +
                     prim(IV3, k, j, i) * prim(IV3, k, j, i));

    return 0.5 * prim(IDN, k, j, i) * V2 * coords.CellVolume(k, j, i);
  }));

  derived_fields.push_back(MakeDerivedField(
    "SoundSpeed", 1,
    DERIVED_CELL_FUNCTION {
    return Kokkos::sqrt(gamma * prim(IPR, k, j, i) / prim(IDN, k, j, i));
  }));

  derived_fields.push_back(MakeDerivedField(
    "AlfvenSpeed", 1,
    DERIVED_CELL_FUNCTION {
      const auto B2 = (prim(IB1, k, j, i) * prim(IB1, k, j, i) +
                      prim(IB2, k, j, i) * prim(IB2, k, j, i) +
                      prim(IB3, k, j, i) * prim(IB3, k, j, i));
      
      return Kokkos::sqrt(B2 / prim(IDN, k, j, i));
  }));

  derived_fields.push_back(MakeDerivedField(
    "SonicMach", 1,
    DERIVED_CELL_FUNCTION {
      //obtain current velocity;
      const auto vel2 = (prim(IV1, k, j, i) * prim(IV1, k, j, i) +
                          prim(IV2, k, j, i) * prim(IV2, k, j, i) +
                          prim(IV3, k, j, i) * prim(IV3, k, j, i));

      const auto c_s = Kokkos::sqrt(gamma * prim(IPR, k, j, i) /
                                      prim(IDN, k, j, i)); // speed of sound

      return Kokkos::sqrt(vel2) / c_s;
  }));

  derived_fields.push_back(MakeDerivedField(
    "AlfvenMach", 1,
    DERIVED_CELL_FUNCTION {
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

  derived_fields.push_back(MakeDerivedField(
    "PlasmaBeta", 1,
    DERIVED_CELL_FUNCTION {
    const auto B2 = (prim(IB1, k, j, i) * prim(IB1, k, j, i) +
                        prim(IB2, k, j, i) * prim(IB2, k, j, i) +
                        prim(IB3, k, j, i) * prim(IB3, k, j, i));
    
    return prim(IPR, k, j, i) / (0.5*B2);
  }));

//   derived_fields.push_back(MakeDerivedField(
//     "EddyTurnoverTime", 1,
//     DERIVED_CELL_FUNCTION {

//     //obtain current velocity;
//     const auto vel2 = (prim(IV1, k, j, i) * prim(IV1, k, j, i) +
//                         prim(IV2, k, j, i) * prim(IV2, k, j, i) +
//                         prim(IV3, k, j, i) * prim(IV3, k, j, i));

//     return 0.5 / Kokkos::sqrt(vel2);
//   }));

//    derived_fields.push_back(MakeDerivedField(
//     "VorticityX", 1,
//     DERIVED_CELL_FUNCTION {

//     //dVzdy, dVydz
//     const auto g1 = calc_Vgrad(prim, coords, k, j, i, gamma, 2, 1);
//     const auto g2 = calc_Vgrad(prim, coords, k, j, i, gamma, 1, 2);

//     return g1 - g2;
//   }));

//    derived_fields.push_back(MakeDerivedField(
//     "VorticityY", 1,
//     DERIVED_CELL_FUNCTION {

//     //dVxdz, dVzdx
//     const auto g1 = calc_Vgrad(prim, coords, k, j, i, gamma, 0, 2);
//     const auto g2 = calc_Vgrad(prim, coords, k, j, i, gamma, 2, 0);

//     return g1 - g2;
//   }));

//    derived_fields.push_back(MakeDerivedField(
//     "VorticityZ", 1,
//     DERIVED_CELL_FUNCTION {
//     //dVydx, dVxdy
//     const auto g1 = calc_Vgrad(prim, coords, k, j, i, gamma, 1, 0); 
//     const auto g2 = calc_Vgrad(prim, coords, k, j, i, gamma, 0, 1);

//     return g1 - g2;
//   }));

   derived_fields.push_back(MakeDerivedField(
    "VorticityMagnitude", 1,
    DERIVED_CELL_FUNCTION {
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

//    derived_fields.push_back(MakeDerivedField(
//     "CurrentDensityX", 1,
//     DERIVED_CELL_FUNCTION {
//     //dBzdy, dBydz
//     const auto g1 = calc_Bgrad(prim, coords, k, j, i, gamma, 2, 1);
//     const auto g2 = calc_Bgrad(prim, coords, k, j, i, gamma, 1, 2);

//     return g1 - g2;
//   }));

//    derived_fields.push_back(MakeDerivedField(
//     "CurrentDensityY", 1,
//     DERIVED_CELL_FUNCTION {
//     //dBxdz, dBzdx
//     const auto g1 = calc_Bgrad(prim, coords, k, j, i, gamma, 0, 2);
//     const auto g2 = calc_Bgrad(prim, coords, k, j, i, gamma, 2, 0);

//     return g1 - g2;
//   }));

//    derived_fields.push_back(MakeDerivedField(
//     "CurrentDensityZ", 1,
//     DERIVED_CELL_FUNCTION {
//     //dBydx, dBxdy
//     const auto g1 = calc_Bgrad(prim, coords, k, j, i, gamma, 1, 0);
//     const auto g2 = calc_Bgrad(prim, coords, k, j, i, gamma, 0, 1);

//     return g1 - g2;
//   }));

   derived_fields.push_back(MakeDerivedField(
    "CurrentDensityMagnitude", 1,
    DERIVED_CELL_FUNCTION {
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

//    derived_fields.push_back(MakeDerivedField(
//     "MagneticCurvatureX", 1,
//     DERIVED_CELL_FUNCTION {

//     const auto g1 = calc_Bgrad(prim,coords,k,j,i,gamma, 0, 0);
//     const auto g2 = calc_Bgrad(prim,coords,k,j,i,gamma, 0, 1);
//     const auto g3 = calc_Bgrad(prim,coords,k,j,i,gamma, 0, 2);

//     const auto B2 = (prim(IB1, k, j, i) * prim(IB1, k, j, i) +
//                         prim(IB2, k, j, i) * prim(IB2, k, j, i) +
//                         prim(IB3, k, j, i) * prim(IB3, k, j, i));

//     return (prim(IB1, k, j, i) * g1 + 
//             prim(IB2, k, j, i) * g2 + 
//             prim(IB3, k, j, i) * g3) / B2;
//   }));

//    derived_fields.push_back(MakeDerivedField(
//     "MagneticCurvatureY", 1,
//     DERIVED_CELL_FUNCTION {

//     const auto g1 = calc_Bgrad(prim,coords,k,j,i,gamma, 1, 0);
//     const auto g2 = calc_Bgrad(prim,coords,k,j,i,gamma, 1, 1);
//     const auto g3 = calc_Bgrad(prim,coords,k,j,i,gamma, 1, 2);

//     const auto B2 = (prim(IB1, k, j, i) * prim(IB1, k, j, i) +
//                         prim(IB2, k, j, i) * prim(IB2, k, j, i) +
//                         prim(IB3, k, j, i) * prim(IB3, k, j, i));

//     return (prim(IB1, k, j, i) * g1 + 
//             prim(IB2, k, j, i) * g2 + 
//             prim(IB3, k, j, i) * g3) / B2;
//   }));

//    derived_fields.push_back(MakeDerivedField(
//     "MagneticCurvatureZ", 1,
//     DERIVED_CELL_FUNCTION {

//     const auto g1 = calc_Bgrad(prim,coords,k,j,i,gamma, 2, 0);
//     const auto g2 = calc_Bgrad(prim,coords,k,j,i,gamma, 2, 1);
//     const auto g3 = calc_Bgrad(prim,coords,k,j,i,gamma, 2, 2);

//     const auto B2 = (prim(IB1, k, j, i) * prim(IB1, k, j, i) +
//                         prim(IB2, k, j, i) * prim(IB2, k, j, i) +
//                         prim(IB3, k, j, i) * prim(IB3, k, j, i));

//     return (prim(IB1, k, j, i) * g1 + 
//             prim(IB2, k, j, i) * g2 + 
//             prim(IB3, k, j, i) * g3) / B2;
//   }));

   derived_fields.push_back(MakeDerivedField(
    "MagneticCurvatureMagnitude", 1,
    DERIVED_CELL_FUNCTION {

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

  for (const auto &field : derived_fields) {
    parthenon::Metadata metadata(
        {parthenon::Metadata::Cell, parthenon::Metadata::Derived,
         parthenon::Metadata::OneCopy},
        std::vector<int>{field.num_components});
    pkg->AddField(field.label, metadata);
  }
  pkg->AddParam("Derived/derived_fields", derived_fields);
}

inline void CalculateDerivedFields(parthenon::MeshBlock *pmb) {
  const auto pkg = pmb->packages.Get("Hydro");
  const auto &fields = pkg->Param<FieldList>("Derived/derived_fields");
  for (const auto &field : fields) {
    field.compute(pmb);
  }
}

} // namespace DerivedFields

#endif // DERIVED_DERIVED_FIELDS_HPP_
