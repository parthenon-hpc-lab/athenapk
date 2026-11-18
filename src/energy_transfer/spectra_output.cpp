
#include "spectra_output.hpp"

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
SpectraOutput::SpectraOutput(const OutputParameters &oparams, ParameterInput *pin) : OutputType(oparams) {
    prefix_ = pin->GetOrAddString(oparams.block_name, //block name
                                  "prefix", //variable name
                                  "spectra"); //default value;

    output_params = oparams;

    const auto terms_str = pin->GetOrAddString(oparams.block_name, "terms", "");
    terms_ = input_parsing::SplitCommaList(terms_str);
}

// Run when output is requested.
void SpectraOutput::WriteOutputFile(Mesh *pm, ParameterInput *pin, SimTime *tm,
                                const SignalHandler::OutputSignal signal) {

    auto &md = pm->mesh_data.Get();

    //defining what variables are where in prim
    auto spec = energy_transfer::MakeAthenaPKPrimitiveLiveSpec(
        IDN, IV1, IV2, IV3, IPR, /*has_bfield=*/true, IB1, IB2, IB3);

    //CFG params are setup and stored earlier on;
    auto fields = energy_transfer::GatherLiveFields(pm, md.get(), spec);
    energy_transfer::ConvertConservedToPrimitive(fields);

    auto spectra = energy_transfer::ComputeSpectra(pm, fields, terms_);

    //writing output;
    energy_transfer::WriteResult(prefix_, output_params.file_number, nullptr, &spectra);

    // advance output parameters
    UpdateNextOutput_(pm, tm);
  }