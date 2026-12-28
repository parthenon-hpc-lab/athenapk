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
//! \file self_gravity.cpp
//! \brief Self-gravity package: registers the potential and the Poisson right-hand
//!        side, owns the GMG-based Poisson solver, and applies the gravitational
//!        source term. Ported from Artemis (LANL).

// C++ headers
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

// Parthenon headers
#include <bvals/boundary_conditions_generic.hpp>
#include <coordinates/coordinates.hpp>
#include <parthenon/driver.hpp>
#include <parthenon/package.hpp>
// MANUAL REVIEW: At -O3, GCC (13.3) reports "iteration 1 invokes undefined behavior" for
// the linear prolongation loop in Parthenon's internal_prolongation.hpp once inlined here
// (which is not covered by treating Parthenon headers as system headers). Results of the
// `jeans` problem agree to roundoff between Release and Debug builds, i.e., this is
// likely a false positive, but it should be checked upstream.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Waggressive-loop-optimizations"
#endif
#include <solvers/bicgstab_solver.hpp>
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
#include <solvers/internal_prolongation.hpp>
#include <solvers/mg_solver.hpp>
#include <solvers/solver_utils.hpp>
#include <utils/reductions.hpp>

// AthenaPK headers
#include "../main.hpp" // for IDN
#include "../units.hpp"
#include "poisson_equation.hpp"
#include "self_gravity.hpp"

namespace SelfGravity {

using namespace parthenon::BoundaryFunction;
using namespace parthenon::package::prelude;

// Selector for BC enrollment: matches any variable with the "grav_" prefix.
struct any_grav : public parthenon::variable_names::base_t<true> {
  template <class... Ts>
  KOKKOS_INLINE_FUNCTION any_grav(Ts &&...args)
      : base_t<true>(std::forward<Ts>(args)...) {}
  static std::string name() { return "grav_.*"; }
};

// Zero Dirichlet (phi = 0 on face): FixedFace BC enforces phi(face) = 0 via
// linear extrapolation into ghosts. Constant = 0 here.
template <parthenon::CoordinateDirection DIR, BCSide SIDE>
auto DirZ() {
  return [](std::shared_ptr<MeshBlockData<Real>> &rc, bool coarse) -> void {
    GenericBC<DIR, SIDE, BCType::FixedFace, any_grav>(rc, coarse, 0.0);
  };
}

// Neumann (dphi/dn = 0): just copy from interior, which is Outflow semantics.
template <parthenon::CoordinateDirection DIR, BCSide SIDE>
auto NeuZ() {
  return [](std::shared_ptr<MeshBlockData<Real>> &rc, bool coarse) -> void {
    GenericBC<DIR, SIDE, BCType::Outflow, any_grav>(rc, coarse, 0.0);
  };
}

std::shared_ptr<StateDescriptor> Initialize(ParameterInput *pin) {
  auto pkg = std::make_shared<StateDescriptor>("self_gravity");
  const std::string block_name = "self_gravity";
  const std::string mesh_block = "parthenon/mesh";

  // --- Solver selection ------------------------------------------------------
  // The package is always registered; `<self_gravity> solver` decides whether it does
  // anything. "none" (the default) leaves it empty, like the tracers package.
  const auto solver = pin->GetOrAddString(block_name, "solver", "none");
  PARTHENON_REQUIRE_THROWS(solver == "none" || solver == "multigrid",
                           "Unknown self_gravity/solver: '" + solver +
                               "'. Valid options are 'none' and 'multigrid'.");
  const bool enabled = (solver != "none");
  pkg->AddParam<bool>("enabled", enabled);
  if (!enabled) return pkg;

  // --- Coordinate system check -----------------------------------------------
  // This port supports Cartesian only. AthenaPK currently only supports
  // UniformCartesian anyway, so we just assert and move on.
  // (Parthenon's Coordinates_t is a typedef; check it here at runtime.)
  PARTHENON_REQUIRE(typeid(parthenon::Coordinates_t) ==
                        typeid(parthenon::UniformCartesian),
                    "Self-gravity currently only supports UniformCartesian coordinates.");

  // --- Multigrid required ----------------------------------------------------
  // Packages are set up before the Mesh, so Parthenon has not read its own parameters
  // yet. Only Get them here (no GetOrAdd), so that the defaults stay in Parthenon.
  const bool mg_enabled = pin->DoesParameterExist(mesh_block, "multigrid") &&
                          pin->GetBoolean(mesh_block, "multigrid");
  PARTHENON_REQUIRE(mg_enabled, "Self-gravity requires parthenon/mesh/multigrid = true. "
                                "Set it in your input file.");

  // --- 4 pi G ----------------------------------------------------------------
  // Keep the unitless default out of the input so a restart can distinguish it
  // from an explicit value. Older checkpoints may contain the inserted default.
  const bool has_input_four_pi_G =
      pin->DoesParameterExist(block_name, "four_pi_G") &&
      pin->GetComment(block_name, "four_pi_G") != "# Default value added at run time";
  const Real input_four_pi_G =
      has_input_four_pi_G ? pin->GetReal(block_name, "four_pi_G") : 1.0;
  const auto positive_finite = [](Real value) {
    return std::isfinite(value) && value > 0.0;
  };
  PARTHENON_REQUIRE_THROWS(positive_finite(input_four_pi_G),
                           "self_gravity/four_pi_G must be positive and finite.");

  Real four_pi_G = input_four_pi_G;
  if (pin->DoesBlockExist("units")) {
    const Units units(pin);
    PARTHENON_REQUIRE_THROWS(
        positive_finite(units.code_length_cgs()) &&
            positive_finite(units.code_mass_cgs()) &&
            positive_finite(units.code_time_cgs()),
        "Self-gravity requires positive, finite <units> length, mass, and time scales.");

    four_pi_G = 4.0 * M_PI * units.gravitational_constant();
    PARTHENON_REQUIRE_THROWS(
        positive_finite(four_pi_G),
        "<units> must yield a positive, finite 4*pi*G in code units.");
    constexpr Real relative_tolerance = 1.0e-6;
    if (has_input_four_pi_G &&
        std::abs(input_four_pi_G - four_pi_G) >
            relative_tolerance * std::max(input_four_pi_G, four_pi_G)) {
      std::ostringstream message;
      message << std::setprecision(std::numeric_limits<Real>::max_digits10)
              << "self_gravity/four_pi_G = " << input_four_pi_G
              << " disagrees with 4*pi*G derived from <units> = " << four_pi_G
              << " in code units. Remove self_gravity/four_pi_G or make it match.";
      PARTHENON_THROW(message.str());
    }
  }
  pkg->AddParam("four_pi_G", four_pi_G);

  // Match Parthenon's active dimensions and its default mesh boundary of outflow.
  const int ndim = pin->GetInteger(mesh_block, "nx3") > 1   ? 3
                   : pin->GetInteger(mesh_block, "nx2") > 1 ? 2
                                                            : 1;
  bool fully_periodic = true;
  auto read_bc = [&](const std::string &face, bool active) {
    auto grav_bc = pin->GetOrAddString(block_name, face, "default");
    PARTHENON_REQUIRE_THROWS(grav_bc == "default" || grav_bc == "zero" ||
                                 grav_bc == "neumann",
                             "Invalid self_gravity/" + face + ": " + grav_bc);
    if (!active) return grav_bc;

    const auto mesh_bc = pin->DoesParameterExist(mesh_block, face)
                             ? pin->GetString(mesh_block, face)
                             : "outflow";
    const bool periodic = mesh_bc == "periodic";
    fully_periodic = fully_periodic && periodic;

    // The final potential exchange invokes the mesh BC on a gravity-only container
    // even when the solver uses packed physical boundaries.
    PARTHENON_REQUIRE_THROWS(
        periodic || mesh_bc == "outflow" || mesh_bc == "reflecting",
        "Self-gravity with parthenon/mesh/" + face + " = " + mesh_bc +
            " is currently unsupported. The mesh boundary callback needs to be "
            "checked and tested with gravity-only data.");
    PARTHENON_REQUIRE_THROWS(!periodic || grav_bc == "default",
                             "self_gravity/" + face + " = " + grav_bc +
                                 " is currently unsupported with " + "parthenon/mesh/" +
                                 face + " = periodic. Set self_gravity/" + face +
                                 " = default to inherit the periodic mesh topology.");
    // AthenaPK's reflecting callback fills cons only.
    PARTHENON_REQUIRE_THROWS(
        mesh_bc != "reflecting" || grav_bc != "default",
        "self_gravity/" + face + " = default is currently unsupported with " +
            "parthenon/mesh/" + face + " = reflecting. The reflecting callback " +
            "only fills hydro fields. Set self_gravity/" + face + " to zero or neumann.");
    return grav_bc;
  };
  const auto b_ix1 = read_bc("ix1_bc", true);
  const auto b_ox1 = read_bc("ox1_bc", true);
  const auto b_ix2 = read_bc("ix2_bc", ndim > 1);
  const auto b_ox2 = read_bc("ox2_bc", ndim > 1);
  const auto b_ix3 = read_bc("ix3_bc", ndim > 2);
  const auto b_ox3 = read_bc("ox3_bc", ndim > 2);

  // --- Jeans swindle ---------------------------------------------------------
  const bool use_swindle =
      pin->GetOrAddBoolean(block_name, "use_swindle", fully_periodic);
  PARTHENON_REQUIRE_THROWS(
      !fully_periodic || use_swindle,
      "Self-gravity on a fully periodic mesh without mean subtraction is currently "
      "unsupported. Set self_gravity/use_swindle = true.");
  if (use_swindle && !fully_periodic) {
    PARTHENON_WARN(
        "Jeans swindle enabled on non-fully-periodic mesh. Proceed carefully.");
  }
  pkg->AddParam("use_swindle", use_swindle);

  // --- phi boundary condition enrollment -------------------------------------
  using BF = parthenon::BoundaryFace;
  constexpr auto LL = BCSide::Inner;
  constexpr auto RR = BCSide::Outer;
  if (b_ix1 == "zero")
    pkg->UserBoundaryFunctions[BF::inner_x1].push_back(DirZ<parthenon::X1DIR, LL>());
  if (b_ox1 == "zero")
    pkg->UserBoundaryFunctions[BF::outer_x1].push_back(DirZ<parthenon::X1DIR, RR>());
  if (b_ix2 == "zero")
    pkg->UserBoundaryFunctions[BF::inner_x2].push_back(DirZ<parthenon::X2DIR, LL>());
  if (b_ox2 == "zero")
    pkg->UserBoundaryFunctions[BF::outer_x2].push_back(DirZ<parthenon::X2DIR, RR>());
  if (b_ix3 == "zero")
    pkg->UserBoundaryFunctions[BF::inner_x3].push_back(DirZ<parthenon::X3DIR, LL>());
  if (b_ox3 == "zero")
    pkg->UserBoundaryFunctions[BF::outer_x3].push_back(DirZ<parthenon::X3DIR, RR>());
  if (b_ix1 == "neumann")
    pkg->UserBoundaryFunctions[BF::inner_x1].push_back(NeuZ<parthenon::X1DIR, LL>());
  if (b_ox1 == "neumann")
    pkg->UserBoundaryFunctions[BF::outer_x1].push_back(NeuZ<parthenon::X1DIR, RR>());
  if (b_ix2 == "neumann")
    pkg->UserBoundaryFunctions[BF::inner_x2].push_back(NeuZ<parthenon::X2DIR, LL>());
  if (b_ox2 == "neumann")
    pkg->UserBoundaryFunctions[BF::outer_x2].push_back(NeuZ<parthenon::X2DIR, RR>());
  if (b_ix3 == "neumann")
    pkg->UserBoundaryFunctions[BF::inner_x3].push_back(NeuZ<parthenon::X3DIR, LL>());
  if (b_ox3 == "neumann")
    pkg->UserBoundaryFunctions[BF::outer_x3].push_back(NeuZ<parthenon::X3DIR, RR>());

  // Cache the per-face BC type (0=default/other, 1=zero/Dirichlet, 2=neumann/outflow) so
  // the packed PoissonEquation::SetBoundary can apply them without the per-block BC
  // dispatch. Order matches parthenon::BoundaryFace:
  // inner_x1,outer_x1,inner_x2,outer_x2,inner_x3,outer_x3.
  auto bc_code = [](const std::string &s) {
    return s == "zero" ? 1 : (s == "neumann" ? 2 : 0);
  };
  std::array<int, 6> grav_bc_face_type = {bc_code(b_ix1), bc_code(b_ox1), bc_code(b_ix2),
                                          bc_code(b_ox2), bc_code(b_ix3), bc_code(b_ox3)};
  pkg->AddParam("grav_bc_face_type", grav_bc_face_type);
  // Runtime escape hatch / A-B switch: self_gravity/packed_bc=false forces the original
  // per-block ApplyBoundaryConditionsOnCoarseOrFineMD path inside SetBoundary.
  pkg->AddParam("grav_packed_bc", pin->GetOrAddBoolean(block_name, "packed_bc", true));

  // --- Fields ----------------------------------------------------------------
  // phi: solution variable. Needs ghost fill, fluxes, GMG prolong/restrict for AMR MG.
  {
    std::vector<parthenon::MetadataFlag> flags{
        Metadata::Cell,       Metadata::Derived,     Metadata::FillGhost,
        Metadata::WithFluxes, Metadata::GMGRestrict, Metadata::GMGProlongate};
    Metadata m(flags);
    // Linear prolongation fills the potential ghosts at coarse-fine interfaces.
    m.RegisterRefinementOps<parthenon::refinement_ops::ProlongateSharedLinear,
                            parthenon::refinement_ops::RestrictAverage>();
    pkg->AddField<grav::phi>(m);
  }
  // rhs: source. Derived, OneCopy. Matches upstream Parthenon poisson_gmg example.
  // rhs carries FillGhost + refinement ops to match Artemis: the GMG V-cycle
  // restricts/exchanges rhs across ranks, so it needs ghost data and AMR ops.
  {
    Metadata m(
        {Metadata::Cell, Metadata::Derived, Metadata::OneCopy, Metadata::FillGhost});
    m.RegisterRefinementOps<parthenon::refinement_ops::ProlongateSharedLinear,
                            parthenon::refinement_ops::RestrictAverage>();
    pkg->AddField<grav::rhs>(m);
  }
  auto energy_work = EnergyWork::stage;
  if (ProblemResetsEnergy) {
    energy_work = EnergyWork::none;
  } else if (pin->GetString("parthenon/time", "integrator") == "vl2") {
    energy_work = EnergyWork::time_centered;
    // The reference potential is copied with its ghosts before each step.
    pkg->AddField<grav::phi0>(
        Metadata({Metadata::Cell, Metadata::Derived, Metadata::OneCopy}));
  }
  pkg->AddParam("energy_work", energy_work);
  // Whether this process has taken a step yet; see AddStepStartTasks.
  pkg->AddParam<bool>("stepped", false, Params::Mutability::Mutable);

  // NOTE: the Poisson RHS is deliberately NOT assembled from FillDerived. It was, and
  // that made the result depend on package iteration order: Update::FillDerived loops
  // over Packages::AllPackages(), which is a Dictionary = std::unordered_map, so whether
  // this package ran before or after Hydro's ConsToPrim (i.e. whether the RHS saw this
  // step's or the previous step's density, floored or unfloored) was decided by hash
  // order and could silently flip when an unrelated package was registered. The RHS is
  // now built as an explicit task at the head of AddSolvePoissonTasks, where the task
  // graph fixes the ordering.

  // --- Solver construction ---------------------------------------------------
  using PoissEq = PoissonEquation<grav::phi>;
  using prolongator_t = parthenon::solvers::ProlongationBlockInteriorZeroDirichlet;
  using preconditioner_t = parthenon::solvers::MGSolver<PoissEq, prolongator_t>;
  const std::string solver_params_block = block_name + "/multigrid_solver_params";
  // BiCGSTAB with a geometric multigrid preconditioner. Pure multigrid (MGSolver on its
  // own) is not offered: on AMR meshes its V-cycles stall above the tolerance.
  auto psolver =
      std::make_shared<parthenon::solvers::BiCGSTABSolver<PoissEq, preconditioner_t>>(
          /*container_base=*/"base",
          /*container_u=*/"self_gravity_phi",
          /*container_rhs=*/"self_gravity_rhs", pin, solver_params_block,
          PoissEq(pin, block_name));
  const auto &solver_params = psolver->GetParams();
  pkg->AddParam("absolute_residual_tolerance",
                *solver_params.absolute_residual_tolerance);
  pkg->AddParam("relative_residual_tolerance",
                *solver_params.relative_residual_tolerance);
  pkg->AddParam("volume_weight", solver_params.volume_weight);
  pkg->AddParam("rhs_norm_squared", std::make_shared<parthenon::AllReduce<Real>>());
  pkg->AddParam<std::shared_ptr<parthenon::solvers::SolverBase>>("solver_pointer",
                                                                 psolver);

  return pkg;
}

// FillPoissonRHS: assemble rhs = 4 pi G (rho - rho_mean) from the conserved density, on
// the interior cells; the solvers read only the interior of the right-hand side.
TaskStatus FillPoissonRHS(MeshData<Real> *md, MeshData<Real> *md_solver_rhs) {
  auto pm = md->GetParentPointer();
  auto &grav_pkg = pm->packages.Get("self_gravity");
  const bool use_swindle = grav_pkg->Param<bool>("use_swindle");
  const Real four_pi_G = grav_pkg->Param<Real>("four_pi_G");

  // Conserved density includes the stage's transport, mass sources, and density floor.
  const auto &cons_pack = md->PackVariables(std::vector<std::string>{"cons"});
  auto &resolved = pm->resolved_packages;
  auto desc_rhs = parthenon::MakePackDescriptor<grav::rhs>(resolved.get());
  auto rhs_pack = desc_rhs.GetPack(md);

  IndexRange ib = md->GetBoundsI(IndexDomain::interior);
  IndexRange jb = md->GetBoundsJ(IndexDomain::interior);
  IndexRange kb = md->GetBoundsK(IndexDomain::interior);
  const int nblocks = md->NumBlocks();

  // --- Mean density (for Jeans swindle) via par_reduce + MPI Allreduce -------
  // NOTE: this task runs once per MeshData partition, so the reduction below only
  // covers this partition's blocks while the MPI_Allreduce is collective over
  // MPI_COMM_WORLD. With more than one partition per rank that is (a) not the global
  // mean and (b) a deadlock risk, because DefaultNumPartitions() =
  // ceil(nblocks/pack_size) can differ between ranks under AMR load balancing, so
  // ranks would enter the collective a different number of times. Guard until the
  // mean is hoisted into a single-region task (cf. the AGN-triggering pattern in
  // hydro_driver.cpp, which uses tc.AddRegion(1) for exactly this reason).
  // Both pack_size and packs_per_rank default to one partition per rank, so this
  // cannot fire unless the user sets one of them; with pack_size set it is checked
  // every call, since ceil(nblocks/pack_size) can cross 1 as AMR adds blocks.
  Real grav_mean_rho = 0.0;
  if (use_swindle) {
    PARTHENON_REQUIRE(
        pm->DefaultNumPartitions() == 1,
        "The Jeans swindle currently requires a single MeshData partition per rank; "
        "unset parthenon/mesh/pack_size and parthenon/mesh/packs_per_rank (both default "
        "to a single partition), or disable the swindle.");
    Real total_mass = 0.0, total_volume = 0.0;
    parthenon::par_reduce(
        parthenon::loop_pattern_mdrange_tag, "SG::TotalMass", parthenon::DevExecSpace(),
        0, nblocks - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
        KOKKOS_LAMBDA(const int b, const int k, const int j, const int i, Real &lmass,
                      Real &lvol) {
          const auto &coords = cons_pack.GetCoords(b);
          const Real vv = coords.CellVolume(k, j, i);
          lvol += vv;
          lmass += cons_pack(b, IDN, k, j, i) * vv;
        },
        Kokkos::Sum<Real>(total_mass), Kokkos::Sum<Real>(total_volume));
    Kokkos::fence();
#ifdef MPI_PARALLEL
    Real buf[2] = {total_mass, total_volume};
    PARTHENON_MPI_CHECK(
        MPI_Allreduce(MPI_IN_PLACE, buf, 2, MPI_PARTHENON_REAL, MPI_SUM, MPI_COMM_WORLD));
    total_mass = buf[0];
    total_volume = buf[1];
#endif
    grav_mean_rho = total_mass / total_volume;
  }

  // --- Fill rhs on the interior ---------------------------------------------
  parthenon::par_for(
      DEFAULT_LOOP_PATTERN, "SG::SetRHS", parthenon::DevExecSpace(), 0, nblocks - 1, kb.s,
      kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        const Real rho = cons_pack(b, IDN, k, j, i);
        rhs_pack(b, te, grav::rhs(), k, j, i) = four_pi_G * (rho - grav_mean_rho);
      });
  if (ProblemPoissonSourceMask != nullptr) ProblemPoissonSourceMask(md);
  // The solver's RHS container uses the same field name as its solution container.
  const auto solver_rhs =
      parthenon::MakePackDescriptor<grav::phi>(md_solver_rhs).GetPack(md_solver_rhs);
  parthenon::par_for(
      DEFAULT_LOOP_PATTERN, "SG::CopyRHS", parthenon::DevExecSpace(), 0, nblocks - 1,
      kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        solver_rhs(b, te, grav::phi(), k, j, i) = rhs_pack(b, te, grav::rhs(), k, j, i);
      });
  return TaskStatus::complete;
}

// ApplyGravityMomentum: momentum += beta dt rho^(l-1) g^(l-1) (Mullen et al. 2021, their
// Eqs. 43-45 applied as in 63 and 67). Both factors are start-of-stage quantities: rho
// from "prim", which this stage's FillDerived has not yet updated, and g from
// grav_phi. The face gravity g_{i+1/2} = -(phi_{i+1} - phi_i)/dx is averaged to the
// cell centre.
TaskStatus ApplyGravityMomentum(MeshData<Real> *md, const Real beta_dt) {
  auto pm = md->GetParentPointer();
  const auto &prim_pack = md->PackVariables(std::vector<std::string>{"prim"});
  const auto &cons_pack = md->PackVariables(std::vector<std::string>{"cons"});
  auto desc_phi = parthenon::MakePackDescriptor<grav::phi>(pm->resolved_packages.get());
  auto phi_pack = desc_phi.GetPack(md);

  IndexRange ib = md->GetBoundsI(IndexDomain::interior);
  IndexRange jb = md->GetBoundsJ(IndexDomain::interior);
  IndexRange kb = md->GetBoundsK(IndexDomain::interior);
  const int ndim = pm->ndim;

  parthenon::par_for(
      DEFAULT_LOOP_PATTERN, "SG::ApplyGravityMomentum", parthenon::DevExecSpace(), 0,
      md->NumBlocks() - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        auto &cons = cons_pack(b);
        const Real rho = prim_pack(b, IDN, k, j, i);
        const auto &coords = cons_pack.GetCoords(b);
        // rho * (g_{i-1/2} + g_{i+1/2}) / 2 * beta dt, per direction
        cons(IM1, k, j, i) -= 0.5 * beta_dt * rho *
                              (phi_pack(b, te, grav::phi(), k, j, i + 1) -
                               phi_pack(b, te, grav::phi(), k, j, i - 1)) /
                              coords.Dxc<1>(k, j, i);
        if (ndim > 1) {
          cons(IM2, k, j, i) -= 0.5 * beta_dt * rho *
                                (phi_pack(b, te, grav::phi(), k, j + 1, i) -
                                 phi_pack(b, te, grav::phi(), k, j - 1, i)) /
                                coords.Dxc<2>(k, j, i);
        }
        if (ndim > 2) {
          cons(IM3, k, j, i) -= 0.5 * beta_dt * rho *
                                (phi_pack(b, te, grav::phi(), k + 1, j, i) -
                                 phi_pack(b, te, grav::phi(), k - 1, j, i)) /
                                coords.Dxc<3>(k, j, i);
        }
      });
  return TaskStatus::complete;
}

template <class Pack>
KOKKOS_FORCEINLINE_FUNCTION Real WorkPotential(const Pack &p, const bool time_centered,
                                               const int b, const int k, const int j,
                                               const int i) {
  const Real phi = p(b, te, grav::phi(), k, j, i);
  return time_centered ? 0.5 * (phi + p(b, te, grav::phi0(), k, j, i)) : phi;
}

// Use the mass fluxes from the continuity update. Time-centered work accounts for
// transport; changes in gravitational energy caused by local mass sources belong
// to those sources. The Runge-Kutta methods evaluate both at the same stage.
TaskStatus ApplyGravityEnergy(MeshData<Real> *md, const Real beta_dt,
                              const bool time_centered) {
  auto pm = md->GetParentPointer();
  const auto &cons_pack = md->PackVariablesAndFluxes(std::vector<std::string>{"cons"});
  auto desc_phi =
      parthenon::MakePackDescriptor<grav::phi, grav::phi0>(pm->resolved_packages.get());
  auto phi_pack = desc_phi.GetPack(md);

  IndexRange ib = md->GetBoundsI(IndexDomain::interior);
  IndexRange jb = md->GetBoundsJ(IndexDomain::interior);
  IndexRange kb = md->GetBoundsK(IndexDomain::interior);
  const int ndim = pm->ndim;

  parthenon::par_for(
      DEFAULT_LOOP_PATTERN, "SG::ApplyGravityEnergy", parthenon::DevExecSpace(), 0,
      md->NumBlocks() - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        auto &cons = cons_pack(b);
        const auto &coords = cons_pack.GetCoords(b);
        const auto phi = [&](const int kk, const int jj, const int ii) {
          return WorkPotential(phi_pack, time_centered, b, kk, jj, ii);
        };
        const Real pc = phi(k, j, i);
        // Per direction: (F_{i-1/2} g_{i-1/2} + F_{i+1/2} g_{i+1/2}) / 2.
        Real de = (cons.flux(X1DIR, IDN, k, j, i) * (phi(k, j, i - 1) - pc) +
                   cons.flux(X1DIR, IDN, k, j, i + 1) * (pc - phi(k, j, i + 1))) /
                  coords.Dxc<1>(k, j, i);
        if (ndim > 1) {
          de += (cons.flux(X2DIR, IDN, k, j, i) * (phi(k, j - 1, i) - pc) +
                 cons.flux(X2DIR, IDN, k, j + 1, i) * (pc - phi(k, j + 1, i))) /
                coords.Dxc<2>(k, j, i);
        }
        if (ndim > 2) {
          de += (cons.flux(X3DIR, IDN, k, j, i) * (phi(k - 1, j, i) - pc) +
                 cons.flux(X3DIR, IDN, k + 1, j, i) * (pc - phi(k + 1, j, i))) /
                coords.Dxc<3>(k, j, i);
        }
        cons(IEN, k, j, i) += 0.5 * beta_dt * de;
      });
  return TaskStatus::complete;
}

} // namespace SelfGravity
