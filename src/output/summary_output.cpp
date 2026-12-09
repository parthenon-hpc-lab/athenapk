//========================================================================================
// AthenaPK - a performance portable block structured AMR astrophysical MHD code.
// Copyright (c) 2020-2026, Athena-Parthenon Collaboration. All rights reserved.
// Licensed under the BSD 3-Clause License (the "LICENSE").
//========================================================================================

#include "summary_output.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <ios>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <unordered_set>
#include<cstdio>

#include "basic_types.hpp"
#include "config.hpp"
#include "globals.hpp"
#include "interface/update.hpp"
#include "kokkos_abstraction.hpp"


// return a string representation of the given enum value.
std::string mapOp(SummaryOperation op) {
    switch (op) {
        case SummaryOperation::max: return "max";
        case SummaryOperation::min: return "min";
        case SummaryOperation::sum: return "sum";
        case SummaryOperation::sqsum: return "sqsum";
        case SummaryOperation::mean: return "mean";
        case SummaryOperation::sqmean: return "sqmean";
    }

    PARTHENON_THROW("Invalid SummaryOperation supplied.");
    return("ERR");
}

// defining constructor for SummaryOutput
SummaryOutput::SummaryOutput(const OutputParameters &oparams,
                             ParameterInput *pin) : OutputType(oparams) {
    prefix_ = pin->GetOrAddString(oparams.block_name, "prefix", "summary",
                                    "Prefix of the summary files.");

    auto variables_ = pin->GetVector<std::string>(oparams.block_name, "variables");

    output_params = oparams;
}

// this operates at the block level, and results are MPI_REDUCE'd later;
Real applyOperation(MeshData<Real> *md,
                    const std::string &pack_name,
                    const int comp,
                    const SummaryOperation op) {
    // get this specific block's data, used for the par_reduce operations later
    parthenon::MeshBlock *pmb = md->GetBlockData(0)->GetBlockPointer();

    // we pass in a pack_name and a component index (0 for a single scalar);
    const auto &pack = md->PackVariables(std::vector<std::string>{pack_name});

    // getting indices, needed for looping lambdas;
    // doesn't include ghost zones (IndexDomain::interior)
    IndexRange ib = md->GetBlockData(0)->GetBoundsI(IndexDomain::interior);
    IndexRange jb = md->GetBlockData(0)->GetBoundsJ(IndexDomain::interior);
    IndexRange kb = md->GetBlockData(0)->GetBoundsK(IndexDomain::interior);

    // place results in this;
    Real value;

    // if we want the maximum;
    if (op == SummaryOperation::max) {
        pmb->par_reduce(
            "max_" + pack_name,
            0, pack.GetDim(5) - 1,  // block dimensions
            kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,  // spatial dimensions,
            KOKKOS_LAMBDA(const int b,
                          const int k,
                          const int j,
                          const int i, Real &lmax) {
                if (lmax < pack(b, comp, k, j, i))
                    {lmax = pack(b, comp, k, j, i);}
            },
            Kokkos::Max<Real>(value));  // what final operation to apply

    } else if (op == SummaryOperation::min) {
        pmb->par_reduce(
            "min_" + pack_name,
            0, pack.GetDim(5) - 1,  // block dimensions
            kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,  // spatial dimensions,
            KOKKOS_LAMBDA(const int b,
                          const int k,
                          const int j,
                          const int i, Real &lmin) {
                if (lmin > pack(b, comp, k, j, i))
                    {lmin = pack(b, comp, k, j, i);}
            },
            Kokkos::Min<Real>(value));  // what final operation to apply

    } else {  // default case for sum, mean;
        pmb->par_reduce(
            "sum_" + pack_name,
            0, pack.GetDim(5) - 1,  // block dimensions
            kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,  // spatial dimensions,
            KOKKOS_LAMBDA(const int b,
                          const int k,
                          const int j,
                          const int i, Real &lval) {
                const auto &coords = pack.GetCoords(b);
                Real t = pack(b, comp, k, j, i);

                if (op == SummaryOperation::sum)    {lval += t;}
                if (op == SummaryOperation::sqsum)  {lval += t * t;}
                if (op == SummaryOperation::mean)   {lval += t * coords.CellVolume(k, j, i);}
                if (op == SummaryOperation::sqmean) {lval += t * t * coords.CellVolume(k, j, i);}
            },
            value);
    }

    // now, value contains the requested rank-level summary value.
    return value;
}

// Largely built on the existing history file implementation in parthenon
void SummaryOutput::WriteOutputFile(Mesh *pm, ParameterInput *pin, SimTime *tm,
                                const SignalHandler::OutputSignal signal) {
    // copying from history.cpp in parthenon/src/outputs
    // Get "base" MeshData, which always exists but may not be populated yet
    auto &md_base = pm->mesh_data.Get();
    // Populated with all blocks
    if (md_base->NumBlocks() == 0) {
        md_base->Initialize(pm->block_list, pm);
    } else if (md_base->NumBlocks() != pm->block_list.size()) {
        PARTHENON_WARN(
            "Resetting \"base\" MeshData to contain all blocks. This indicates that "
            "the \"base\" MeshData container has been modified elsewhere. Double check "
            "that the modification was intentional and is compatible with this reset.")
        md_base->Initialize(pm->block_list, pm);
    }

    // md_data now contains a MeshData<Real>, can be passed to a function.

    auto variables_ = pin->GetVector<std::string>(output_params.block_name, "variables");

    // preparing vector containing each enum for each operation.
    std::vector<SummaryOperation> ops = {
        SummaryOperation::min, 
        SummaryOperation::max, 
        SummaryOperation::sum, 
        SummaryOperation::sqsum, 
        SummaryOperation::mean, 
        SummaryOperation::sqmean
    };

    // storing the values we calculated;
    std::vector<SummaryValue> vals;

    // for each variable;
    for (auto &var : variables_) {
        auto &rc = md_base->GetBlockData(0);
        const int ncomp = rc->Get(var).NumComponents();

        // for every component;
        for (int comp {0}; comp < ncomp; comp++) {
            // for each operation on that component;
            for (auto &op : ops) {
                SummaryValue val = {var, comp, op,
                                    applyOperation(md_base.get(), var, comp, op)};

                // adding this value result to the vector.
                vals.emplace_back(val);
            }
        }
    }

    // now that we've done this, we need to account for rank comm;
#ifdef MPI_PARALLEL
  // Need fence so result is ready prior to MPI call
  Kokkos::fence();

  // for each SummaryValue;
  for (SummaryValue &sv : vals) {
    // determine what kind of MPI operation;
    MPI_Op usr_op;
    if      (sv.op == SummaryOperation::max) {usr_op = MPI_MAX;}
    else if (sv.op == SummaryOperation::min) {usr_op = MPI_MIN;}
    else                                     {usr_op = MPI_SUM;}

    if (Globals::my_rank == 0) {  // on the host rank
      PARTHENON_MPI_CHECK(MPI_Reduce(MPI_IN_PLACE,  // buffer and final value share space
                                     &(sv.value),  // REFERENCE to first elemnt of buffer
                                     1,  // only a single value
                                     MPI_PARTHENON_REAL,  // what data type
                                     usr_op,  // what kind of reduction is this?
                                     0,  // what rank recieves the final reduction?
                                     MPI_COMM_WORLD));  // what comm buffer?
    } else {  // on everybody else
      PARTHENON_MPI_CHECK(MPI_Reduce(&(sv.value),  // What to comm with?
                                     &(sv.value),  // REFERENCE to buffer start
                                     1,  // only a single value
                                     MPI_PARTHENON_REAL,  // what data type
                                     usr_op,  // what kind of reduction is this?
                                     0,  // what rank recieves the final reduction?
                                     MPI_COMM_WORLD));  // what comm buffer?
    }
}

#endif  // MPI_PARALLEL

    // now, the rank 0 contains reduced across all blocks.

    // only rank 0 is allowed to write the file out;
    // again, copying largely from parthenon/src/outputs/history.cpp;
    if (Globals::my_rank == 0) {
        std::string fname;
        fname.assign(output_params.file_basename);
        fname.append(".");
        fname.append(output_params.file_id);
        fname.append(".sum");

        // open file for output
        FILE *pfile;
        std::stringstream msg;
        if ((pfile = std::fopen(fname.c_str(), "a")) == nullptr) {
        msg << "### FATAL ERROR in function [OutputType::SummaryOutput]" << std::endl
            << "Output file '" << fname << "' could not be opened";
        PARTHENON_FAIL(msg);
        }

        // this is an opaque bit of code;
        // mainly what it does is iterate over available labels, printing each
        static std::unordered_set<std::string> ids_output;
        if (!ids_output.count(output_params.file_id)) {
        std::fprintf(pfile, "Time");
        std::fprintf(pfile, ",Cycle");
        for (SummaryValue &sv : vals) {
            const auto &var = md_base->GetBlockData(0)->Get(sv.variable);
            const auto labels = var.metadata().getComponentLabels();

            std::string label = sv.variable;

            if (var.NumComponents() > 1) {
                const std::string component_label =
                    (sv.component >= 0 && sv.component < labels.size())
                        ? labels[sv.component]
                        : std::to_string(sv.component);

                label += "-" + component_label;
            }

            // I figure == is uncommon enough in variable names to act as a delimiter here
            std::fprintf(pfile, ",%s==%s", label.c_str(), mapOp(sv.op).c_str());
        }

        std::fprintf(pfile, "\n");  // terminate line
        ids_output.insert(output_params.file_id);
        }

        // write history variables
        std::fprintf(pfile, "%e", tm->time);
        std::fprintf(pfile, ",%12d", tm->ncycle);
        for (SummaryValue &sv : vals) {
            std::fprintf(pfile, ",%e", sv.value);
        }
        std::fprintf(pfile, "\n"); // terminate line
        std::fclose(pfile);
    }

    // advance output parameters
    UpdateNextOutput_(pm, tm);
  }
