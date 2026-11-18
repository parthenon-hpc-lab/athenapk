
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



//copied from energy_transfer;
//  existed in anonymous namespace, but i want them :(
// Trims ASCII whitespace from both ends, so "UBT, UBP" and "UBT,UBP" parse
// identically -- a token that's all whitespace comes back empty and is
// dropped by SplitCommaList's caller.
std::string Trim(const std::string &s) {
  const auto first = s.find_first_not_of(" \t\n\r");
  if (first == std::string::npos) return "";
  const auto last = s.find_last_not_of(" \t\n\r");
  return s.substr(first, last - first + 1);
}

std::vector<std::string> SplitCommaList(const std::string &s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string token;
  while (std::getline(ss, token, ',')) {
    token = Trim(token);
    if (!token.empty()) out.push_back(token);
  }
  return out;
}

// energy_transfer/mode= is just the set of axes that are decomposed: any
// subset of donor/mediator/receiver, in any order. An empty list decomposes
// nothing (one global number per term); "donor,receiver" is the default.
energy_transfer::DecompositionMode ParseDecompositionMode(const std::string &s) {
  energy_transfer::DecompositionMode mode{false, false, false};
  for (const auto &axis : SplitCommaList(s)) {
    if (axis == "donor") {
      mode.donor_resolved = true;
    } else if (axis == "mediator") {
      mode.mediator_resolved = true;
    } else if (axis == "receiver") {
      mode.receiver_resolved = true;
    } else {
      PARTHENON_FAIL(("energy_transfer: unknown mode axis '" + axis +
                      "' -- energy_transfer/mode= takes any comma-separated subset of "
                      "donor, mediator, receiver")
                         .c_str());
    }
  }
  return mode;
}

//copied from energy_transfer_offline/input_deck;
//  original made some assumptions about setup that I needed to change.
energy_transfer::BinningSpec ParseBinningSpecFromKeys(parthenon::ParameterInput *pin,
                                                      const OutputParameters &oparams,
                                                      const std::string &binning_key,
                                                      const std::string &num_shells_key,
                                                      const std::string &shell_edges_key) {
  const auto binning_str = pin->GetOrAddString(oparams.block_name, binning_key, "lin");
  const auto num_shells = pin->GetOrAddInteger(oparams.block_name, num_shells_key, 20);
  if (binning_str == "lin") return energy_transfer::BinningSpec::Linear(num_shells);
  if (binning_str == "log") return energy_transfer::BinningSpec::Log(num_shells);
  if (binning_str == "custom") {
    const auto edges_str = pin->GetOrAddString(oparams.block_name, shell_edges_key, "");
    std::vector<energy_transfer::Real> edges;
    for (const auto &token : SplitCommaList(edges_str)) {
      edges.push_back(static_cast<energy_transfer::Real>(std::stod(token)));
    }
    PARTHENON_REQUIRE_THROWS(edges.size() >= 2,
                             "energy_transfer/" + binning_key +
                                 "=custom requires energy_transfer/" + shell_edges_key +
                                 " to list at least 2 comma-separated bin-edge values, e.g. " +
                                 shell_edges_key + " = 0.5,1.5,2.5,16.0,26.5,28.5,32.0");
    return energy_transfer::BinningSpec::Custom(std::move(edges));
  }
  PARTHENON_FAIL(("energy_transfer/" + binning_key + " must be 'lin', 'log', or 'custom'").c_str());
  return energy_transfer::BinningSpec::Linear(num_shells);
}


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
    const auto default_binning = ParseBinningSpecFromKeys(pin, oparams, "binning", "num_shells", "shell_edges");
    
    cfg.donor_binning = pin->DoesParameterExist(oparams.block_name, "donor_binning")
        ? ParseBinningSpecFromKeys(pin, oparams, "donor_binning", "donor_num_shells", "donor_shell_edges")
        : default_binning;

    cfg.mediator_binning = pin->DoesParameterExist(oparams.block_name, "mediator_binning")
        ? ParseBinningSpecFromKeys(pin, oparams, "mediator_binning", "mediator_num_shells", "mediator_shell_edges")
        : default_binning;

    cfg.receiver_binning = pin->DoesParameterExist(oparams.block_name, "receiver_binning")
        ? ParseBinningSpecFromKeys(pin, oparams, "receiver_binning", "receiver_num_shells", "receiver_shell_edges")
        : default_binning;

    const auto terms_str = pin->GetOrAddString(oparams.block_name, "terms", "");
    cfg.terms = SplitCommaList(terms_str);

    const auto mode_str = pin->GetOrAddString(oparams.block_name, "mode", "donor,receiver");
    cfg.mode = ParseDecompositionMode(mode_str);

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

    std::cout << cfg_.donor_binning.num_shells << std::endl;

    auto transfer = energy_transfer::ComputeEnergyTransfer(pm, fields, cfg_);

    //writing output;
    energy_transfer::WriteResult(prefix_, output_params.file_number, &transfer, nullptr);

    // advance output parameters
    UpdateNextOutput_(pm, tm);
  }