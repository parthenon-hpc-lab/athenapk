
#include "transfer_output.hpp"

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

#include "basic_types.hpp"
#include "config.hpp"
#include "globals.hpp"
#include "interface/update.hpp"
#include "kokkos_abstraction.hpp"

#include "input_parsing.hpp"

//Setup function.
TransferOutput::TransferOutput(const OutputParameters &oparams, ParameterInput *pin) : OutputType(oparams) {
    prefix_ = pin->GetOrAddString(oparams.block_name, //block name
                                  "prefix", //variable name
                                  "transfer"); //default value;

    output_params = oparams;

    energy_transfer::ShellTransferConfig cfg;

    //yanked basically all of this from the tools/energy_transfer_offline/input_deck.cpp file.
    //  why reinvent the wheel? <--- laziest human being on planet earth
    
    //default binning
    const auto default_binning = input_parsing::ParseBinningSpecFromKeys(pin, oparams, "binning", "num_shells", "shell_edges");
    
    cfg.donor_binning = pin->DoesParameterExist(oparams.block_name, "donor_binning")
        ? input_parsing::ParseBinningSpecFromKeys(pin, oparams, "donor_binning", "donor_num_shells", "donor_shell_edges")
        : default_binning;

    cfg.mediator_binning = pin->DoesParameterExist(oparams.block_name, "mediator_binning")
        ? input_parsing::ParseBinningSpecFromKeys(pin, oparams, "mediator_binning", "mediator_num_shells", "mediator_shell_edges")
        : default_binning;

    cfg.receiver_binning = pin->DoesParameterExist(oparams.block_name, "receiver_binning")
        ? input_parsing::ParseBinningSpecFromKeys(pin, oparams, "receiver_binning", "receiver_num_shells", "receiver_shell_edges")
        : default_binning;

    const auto terms_str = pin->GetOrAddString(oparams.block_name, "terms", "");
    cfg.terms = input_parsing::SplitCommaList(terms_str);

    const auto mode_str = pin->GetOrAddString(oparams.block_name, "mode", "donor,receiver");
    cfg.mode = input_parsing::ParseDecompositionMode(mode_str);

    cfg_ = cfg;
}

// Run when output is requested.
void TransferOutput::WriteOutputFile(Mesh *pm, ParameterInput *pin, SimTime *tm,
                                const SignalHandler::OutputSignal signal) {

    auto &md = pm->mesh_data.Get();

    //defining what variables are where in prim
    auto spec = energy_transfer::MakeAthenaPKPrimitiveLiveSpec(
        IDN, IV1, IV2, IV3, IPR, /*has_bfield=*/true, IB1, IB2, IB3);

    //CFG params are setup and stored earlier on;
    auto fields = energy_transfer::GatherLiveFields(pm, md.get(), spec);
    energy_transfer::ConvertConservedToPrimitive(fields);

    auto transfer = energy_transfer::ComputeEnergyTransfer(pm, fields, cfg_);

    //writing output;
    energy_transfer::WriteResult(prefix_, output_params.file_number, &transfer, nullptr);

    // advance output parameters
    UpdateNextOutput_(pm, tm);
  }