//========================================================================================
// AthenaPK - a performance portable block structured AMR astrophysical MHD code.
// Copyright (c) 2024-2026, Athena-Parthenon Collaboration. All rights reserved.
// Licensed under the BSD 3-Clause License (the "LICENSE").
//========================================================================================
// Particles implementation refactored from https://github.com/lanl/phoebus
//========================================================================================
// © 2021-2023. Triad National Security, LLC. All rights reserved.
// This program was produced under U.S. Government contract
// 89233218CNA000001 for Los Alamos National Laboratory (LANL), which
// is operated by Triad National Security, LLC for the U.S.
// Department of Energy/National Nuclear Security Administration. All
// rights in the program are reserved by Triad National Security, LLC,
// and the U.S. Department of Energy/National Nuclear Security
// Administration. The Government is granted for itself and others
// acting on its behalf a nonexclusive, paid-up, irrevocable worldwide
// license in this material to reproduce, prepare derivative works,
// distribute copies to the public, perform publicly and display
// publicly, and to permit others to do so.
//========================================================================================
// This file was made in part with generative AI (Claude Sonnet 5).
//========================================================================================

#include <string>
#include <vector>

// Parthenon headers
#include "basic_types.hpp"
#include "kokkos_abstraction.hpp"
#include "pack/sparse_pack/make_pack_descriptor.hpp"
#include "parthenon_array_generic.hpp"
#include "utils/error_checking.hpp"
#include <parthenon/package.hpp>

// AthenaPK headers
#include "../eos/adiabatic_glmmhd.hpp"
#include "../eos/adiabatic_hydro.hpp"
#include "../main.hpp"
#include "custom_rng.hpp"
#include "particles_utils.hpp"

namespace ParticlesUtils {
using namespace parthenon::package::prelude;
using parthenon::Coordinates_t;
using utils::custom_rng::hash;
using utils::custom_rng::random_double;
using utils::custom_rng::SeedFromIndices;

/* ===============================================================================
InjectParticles: called at each timestep, inject new particles in cells fulfilling
a criterion indicated in the input parameter list. Since particles can't be injected
at all timesteps (this would lead to a divergence of the particles population, these
are injected in a stochastic way, based on a target number of particle per cell and
per unit time.
=============================================================================== */

template <class EOS>
TaskStatus InjectParticles(MeshBlockData<Real> *mbd, parthenon::SimTime &tm,
                           const std::string &pkg_name, const EOS &eos) {
  (void)eos; // Not needed by the tracers path; threaded through for future packages
             // (e.g. star formation's cell-to-particle mass transfer) that do.

  auto *pmb = mbd->GetParentPointer();
  auto *pmesh = pmb->pmy_mesh;
  auto &coords = pmb->coords;
  const auto prim = parthenon::MakePackDescriptor(mbd, {"prim"}).GetPack(mbd);
  auto &sd = pmb->meshblock_data.Get()->GetSwarmData();
  // Get meshblock data
  auto particles_pkg = pmb->packages.Get(pkg_name);
  auto hydro_pkg = pmb->packages.Get("Hydro");

  // Loading root grid level
  const int root_level = pmesh->GetRootLevel();
  const int gid = pmb->gid;
  const int block_level = pmb->loc.level();
  const auto ndim = pmb->pmy_mesh->ndim;

  // Getting variable required for temperature
  auto current_time = tm.time;
  Real mbar_over_kb = -1;
  if (hydro_pkg->AllParams().hasKey("mbar_over_kb")) {
    mbar_over_kb = hydro_pkg->Param<Real>("mbar_over_kb");
  }

  // Getting the offsets and copy to host
  auto &off = mbd->Get(pkg_name + "_offsets").data;
  auto host_off = Kokkos::create_mirror_view_and_copy(parthenon::HostMemSpace(), off);

  auto swarm_names = particles_pkg->Param<std::vector<std::string>>("swarm_names");
  // Looping on the N independent swarms
  for (std::size_t k_population = 0; k_population < swarm_names.size(); ++k_population) {

    const std::string &swarm_name = swarm_names[k_population];
    auto &swarm = sd->Get(swarm_name);

    auto injection_enabled =
        particles_pkg->Param<bool>(swarm_name + "_injection_enabled");
    auto removal_enabled = particles_pkg->Param<bool>(swarm_name + "_removal_enabled");

    if (!injection_enabled) continue;

    auto injection_criterion =
        particles_pkg->Param<ParticlesCriterion>(swarm_name + "_injection_criterion");

    Real p_injection = -1.0;
    Real injection_threshold = -1.0;
    InjectionMode injection_mode = InjectionMode::FixedRate; // By default

    // Geometric parameters, only used by ParticlesCriterion::Jet.
    Real jet_radius = -1.0;
    Real jet_offset = -1.0;
    Real jet_thickness = -1.0;
    if (particles_pkg->AllParams().hasKey("jet_radius")) {
      jet_radius = particles_pkg->Param<Real>("jet_radius");
    }
    if (particles_pkg->AllParams().hasKey("jet_offset")) {
      jet_offset = particles_pkg->Param<Real>("jet_offset");
    }
    if (particles_pkg->AllParams().hasKey("jet_thickness")) {
      jet_thickness = particles_pkg->Param<Real>("jet_thickness");
    }
    // Same time-dependent jet axis as the actual kinetic feedback (see
    // cluster/agn_feedback.cpp) -- a tilted/precessing jet then tags the region
    // it actually deposits into, not a fixed z-axis cylinder.
    const cluster::JetCoords jet_coords =
        hydro_pkg->AllParams().hasKey("jet_coords_factory")
            ? hydro_pkg->Param<cluster::JetCoordsFactory>("jet_coords_factory")
                  .CreateJetCoords(current_time)
            : cluster::JetCoords(0.0, 0.0);

    // Here, distinguishing tracer package from other kind of particles (e.g. stars).
    // Each package is responsible for computing p_injection in [0, 1], the probability
    // that a single eligible cell spawns a particle at this timestep.
    if (pkg_name == "tracers") {
      // Tracer-specific injection: particles are injected stochastically at a fixed
      // rate, targeting a given number of tracers per eligible cell reached within
      // a timescale. The refinement scale corrects for the fact that finer levels
      // have smaller cells, so the injection probability is adjusted accordingly
      // to avoid over-injection at high resolution.
      const auto reference_level =
          particles_pkg->Param<int>(swarm_name + "_reference_level");
      const Real scale = (reference_level < 0)
                             ? 1.0
                             : CalculateRefinementScale(pmb->loc.level(), root_level,
                                                        reference_level, ndim);
      const Real injection_rate =
          particles_pkg->Param<Real>(swarm_name + "_injection_rate");
      injection_threshold =
          particles_pkg->Param<Real>(swarm_name + "_injection_threshold");

      // Cap to [0, 1]: at most one particle injected per eligible cell per timestep
      p_injection = std::max(0.0, std::min(1.0, injection_rate * tm.dt * scale));
      injection_mode = InjectionMode::FixedRate;
    } else {
      // Future packages (e.g. star formation) should add a corresponding branch here.
      PARTHENON_THROW("InjectParticles: unsupported particle package '" + pkg_name +
                      "'. Only 'tracers' is currently implemented.");
    }

    IndexRange ib = pmb->cellbounds.GetBoundsI(IndexDomain::interior);
    IndexRange jb = pmb->cellbounds.GetBoundsJ(IndexDomain::interior);
    IndexRange kb = pmb->cellbounds.GetBoundsK(IndexDomain::interior);

    int num_injected_particles_in_block = 0;

    pmb->par_reduce(
        "InjectParticles::FindCells", kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
        KOKKOS_LAMBDA(const int k, const int j, const int i, int &lnpart) {
          if (EvaluateCriterion(injection_criterion, prim, coords, 0, k, j, i,
                                injection_threshold, mbar_over_kb, ndim, jet_radius,
                                jet_offset, jet_thickness, jet_coords)) {

            const Real p_local = (injection_mode == InjectionMode::FixedRate)
                                     ? p_injection
                                     : -1; // Could be replaced by e.g. SFR

            auto seed = SeedFromIndices(k, j, i, gid, static_cast<int>(k_population),
                                        current_time);
            auto rnd = random_double(seed);
            if (rnd < p_local) {
              lnpart += 1;
            }
          }
        },
        Kokkos::Sum<int>(num_injected_particles_in_block));

    // No eligible cell drew a particle for this population this timestep: move on
    // to the next population rather than bailing out of the whole function, which
    // would otherwise silently skip injection for every population after this one.
    if (num_injected_particles_in_block == 0) {
      continue;
    }

    auto injected_particles_context =
        swarm->AddEmptyParticles(num_injected_particles_in_block);
    auto swarm_d = swarm->GetDeviceContext();

    auto &x = swarm->Get<Real>(swarm_position::x::name()).Get();
    auto &y = swarm->Get<Real>(swarm_position::y::name()).Get();
    auto &z = swarm->Get<Real>(swarm_position::z::name()).Get();
    auto &id = swarm->Get<std::uint64_t>(swarm_position::id::name()).Get();
    const bool track_injection_time = swarm->Contains<Real>("injection_time");
    auto t_inj = x.Get();
    if (track_injection_time) t_inj = swarm->Get<Real>("injection_time").Get();

    // Downstream tasks (AdvectTracers, CenterTracers) run before this cycle's
    // FillTracers, so a freshly injected particle needs these set here already.
    auto &vel_x = swarm->Get<Real>("vel_x").Get();
    auto &vel_y = swarm->Get<Real>("vel_y").Get();
    auto &vel_z = swarm->Get<Real>("vel_z").Get();
    const bool trace_level = swarm->Contains<int>("level");
    parthenon::ParArrayND<int> level;
    if (trace_level) level = swarm->Get<int>("level").Get();

    Real lifetime;
    auto ltime = t_inj.Get();
    if (removal_enabled) {
      lifetime = particles_pkg->Param<Real>(swarm_name + "_lifetime");
      ltime = swarm->Get<Real>("lifetime").Get();
    }

    std::uint64_t block_offset = DecodeOffset(host_off(k_population));

    // Slots and IDs go to the injected particles in the cell order of a serial loop
    // (k, then j, then i), by an exclusive scan: an atomic counter would hand them
    // out in the order threads reach it, so IDs, and the Monte Carlo draws keyed on
    // them, would change from run to run and between backends.
    const int ni = ib.e - ib.s + 1;
    const int nj = jb.e - jb.s + 1;
    const int nk = kb.e - kb.s + 1;
    pmb->par_scan(
        "InjectParticles::Initialize", 0, nk * nj * ni - 1,
        KOKKOS_LAMBDA(const int n, int &n_before, const bool &final) {
          const int k = kb.s + n / (nj * ni);
          const int j = jb.s + (n / ni) % nj;
          const int i = ib.s + n % ni;

          if (EvaluateCriterion(injection_criterion, prim, coords, 0, k, j, i,
                                injection_threshold, mbar_over_kb, ndim, jet_radius,
                                jet_offset, jet_thickness, jet_coords)) {

            const Real p_local = (injection_mode == InjectionMode::FixedRate)
                                     ? p_injection
                                     : -1; // Could be replaced by e.g. SFR

            auto seed = SeedFromIndices(k, j, i, gid, static_cast<int>(k_population),
                                        current_time);
            auto rnd = random_double(seed);

            if (rnd < p_local) {
              // n_before: particles injected in the cells before this one
              if (final) {
                const int swarm_idx =
                    injected_particles_context.GetNewParticleIndex(n_before);

                x(swarm_idx) = coords.Xc<1>(i);
                y(swarm_idx) = coords.Xc<2>(j);
                // Always assign z, even in 2D: the (valid, in-bounds) cell center of
                // the current k, so this stays well-defined; leaving it untouched
                // would mean an uninitialized/stale position for
                // dynamically-injected particles in 2D runs.
                z(swarm_idx) = coords.Xc<3>(k);

                id(swarm_idx) = block_offset + n_before;
                if (track_injection_time) t_inj(swarm_idx) = current_time;
                if (removal_enabled) {
                  ltime(swarm_idx) = lifetime;
                }

                // Cell-centered sample, exact since the particle sits at (i, j, k)'s
                // center; matches FillTracers' non-interpolated (Monte Carlo) branch.
                vel_x(swarm_idx) = prim(0, IV1, k, j, i);
                vel_y(swarm_idx) = prim(0, IV2, k, j, i);
                if (ndim == 3) vel_z(swarm_idx) = prim(0, IV3, k, j, i);
                if (trace_level) level(swarm_idx) = block_level;
              }
              n_before += 1;
            }
          }
        });

    block_offset += num_injected_particles_in_block;
    host_off(k_population) = EncodeOffset(block_offset);
    Kokkos::deep_copy(off, host_off);
  }
  return TaskStatus::complete;
}

// Needed since InjectParticles is templated and defined in this translation unit:
// explicitly instantiate for the EOS types it is actually called with.
template TaskStatus InjectParticles<AdiabaticHydroEOS>(MeshBlockData<Real> *,
                                                       parthenon::SimTime &,
                                                       const std::string &,
                                                       const AdiabaticHydroEOS &);
template TaskStatus InjectParticles<AdiabaticGLMMHDEOS>(MeshBlockData<Real> *,
                                                        parthenon::SimTime &,
                                                        const std::string &,
                                                        const AdiabaticGLMMHDEOS &);

/* ===============================================================================
RemoveParticles: loops on particles, check which ones have reach the end of their
lifetime, remove them in such case.
=============================================================================== */

TaskStatus RemoveParticles(MeshBlockData<Real> *mbd, parthenon::SimTime &tm,
                           const std::string &pkg_name) {
  auto *pmb = mbd->GetParentPointer();
  auto &coords = pmb->coords;
  const auto prim = parthenon::MakePackDescriptor(mbd, {"prim"}).GetPack(mbd);
  auto ndim = pmb->pmy_mesh->ndim;
  auto hydro_pkg = pmb->packages.Get("Hydro");
  // Getting variable required for temperature
  auto current_time = tm.time;
  Real mbar_over_kb = -1;
  if (hydro_pkg->AllParams().hasKey("mbar_over_kb")) {
    mbar_over_kb = hydro_pkg->Param<Real>("mbar_over_kb");
  }

  auto particles_pkg = pmb->packages.Get(pkg_name);
  auto &sd = pmb->meshblock_data.Get()->GetSwarmData();
  auto swarm_names = particles_pkg->Param<std::vector<std::string>>("swarm_names");

  // Looping on the N independent swarms
  for (const auto &swarm_name : swarm_names) {

    auto &swarm = sd->Get(swarm_name);

    auto &x = swarm->Get<Real>(swarm_position::x::name()).Get();
    auto &y = swarm->Get<Real>(swarm_position::y::name()).Get();
    auto &z = swarm->Get<Real>(swarm_position::z::name()).Get();

    // Get meshblock data
    auto removal_enabled = particles_pkg->Param<bool>(swarm_name + "_removal_enabled");
    // lifetime-based removal is enabled, skip.
    if (!removal_enabled) {
      continue;
    }

    // If removal is activated, load fields and params
    auto &t_inj = swarm->Get<Real>("injection_time").Get();

    // Assigning default value
    ParticlesCriterion removal_exception_criterion;
    Real removal_exception_threshold;
    bool removal_exception = false;
    auto ltime = t_inj.Get();

    if (removal_enabled) {
      ltime = swarm->Get<Real>("lifetime").Get();
      removal_exception = particles_pkg->Param<bool>(swarm_name + "_removal_exception");
      if (removal_exception) {
        removal_exception_criterion = particles_pkg->Param<ParticlesCriterion>(
            swarm_name + "_removal_exception_criterion");
        removal_exception_threshold =
            particles_pkg->Param<Real>(swarm_name + "_removal_exception_threshold");
      }
    }

    // Looping on the particles and check which ones need to be removed
    auto swarm_d = swarm->GetDeviceContext();
    const int max_active_index = swarm->GetMaxActiveIndex();

    pmb->par_for(
        "RemoveParticles::PartLoop", 0, max_active_index, KOKKOS_LAMBDA(const int n) {
          if (swarm_d.IsActive(n)) {
            int k, j, i;
            swarm_d.Xtoijk(x(n), y(n), z(n), i, j, k);

            if (removal_enabled) {
              // ltime(n) < 0 (e.g. the "-1" default, see Initialize()) means "never
              // removed": elapsed time is always >= 0, so without this guard that
              // sentinel would instead cause immediate removal on the very next
              // call.
              if (ltime(n) >= 0.0 && current_time - t_inj(n) >= ltime(n)) {
                bool keep_particle = false;

                if (removal_exception) {
                  keep_particle = EvaluateCriterion(
                      removal_exception_criterion, prim, coords, 0, k, j, i,
                      removal_exception_threshold, mbar_over_kb, ndim);
                }

                if (keep_particle) {
                  // Keep it until the next step, where the criterion is checked again
                  ltime(n) = current_time - t_inj(n);
                } else {
                  swarm_d.MarkParticleForRemoval(n);
                }
              }
            }
          }
        });

    swarm->RemoveMarkedParticles();
  }

  return TaskStatus::complete;
}

} // namespace ParticlesUtils
