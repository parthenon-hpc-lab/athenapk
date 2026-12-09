#ifndef OUTPUT_SUMMARY_OUTPUT_HPP_
#define OUTPUT_SUMMARY_OUTPUT_HPP_
//========================================================================================
// AthenaPK - a performance portable block structured AMR astrophysical MHD code.
// Copyright (c) 2020-2026, Athena-Parthenon Collaboration. All rights reserved.
// Licensed under the BSD 3-Clause License (the "LICENSE").
//========================================================================================


#include <memory>
#include <string>

#include "Kokkos_Random.hpp"

#include <parthenon/driver.hpp>
#include <parthenon/package.hpp>

using namespace parthenon::driver::prelude;
using namespace parthenon::package::prelude;
using namespace parthenon;


enum class SummaryOperation {max, min, sum, sqsum, mean, sqmean};

// Defining a custom output defining the SummaryOutput type
class SummaryOutput : public OutputType {
    public:
        SummaryOutput(const OutputParameters &oparams, ParameterInput *pin);
        void WriteOutputFile(Mesh *pm, ParameterInput *pin, SimTime *tm,
                            const SignalHandler::OutputSignal signal) override;

    private:
        std::string prefix_;  // output file prefix (block specific)
};

// struct used to hold summary values while outputting.
struct SummaryValue {
    std::string variable;
    int component;
    SummaryOperation op;
    parthenon::Real value;
};

#endif  // OUTPUT_SUMMARY_OUTPUT_HPP_
