#ifndef ENERGY_TRANSFER_PARSING_HPP_
#define ENERGY_TRANSFER_PARSING_HPP_

#include <memory>
#include <string>
#include <sstream>

#include "Kokkos_Random.hpp"

#include <parthenon/driver.hpp>
#include <parthenon/package.hpp>

#include "../main.hpp"

#include "energy_transfer/convert.hpp"
#include "energy_transfer/field_spec.hpp"
#include "energy_transfer/ingest.hpp"
#include "energy_transfer/io_openpmd.hpp"
#include "energy_transfer/shell_transfer.hpp"
#include "energy_transfer/spectra.hpp"

using namespace parthenon::driver::prelude;
using namespace parthenon::package::prelude;
using namespace parthenon;

namespace input_parsing {

//copied from energy_transfer;
//  existed in anonymous namespace, but i want them :(
// Trims ASCII whitespace from both ends, so "UBT, UBP" and "UBT,UBP" parse
// identically -- a token that's all whitespace comes back empty and is
// dropped by SplitCommaList's caller.
inline std::string Trim(const std::string &s) {
  const auto first = s.find_first_not_of(" \t\n\r");
  if (first == std::string::npos) return "";
  const auto last = s.find_last_not_of(" \t\n\r");
  return s.substr(first, last - first + 1);
}

inline std::vector<std::string> SplitCommaList(const std::string &s) {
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
inline energy_transfer::DecompositionMode ParseDecompositionMode(const std::string &s) {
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
inline energy_transfer::BinningSpec ParseBinningSpecFromKeys(parthenon::ParameterInput *pin,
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

}

#endif