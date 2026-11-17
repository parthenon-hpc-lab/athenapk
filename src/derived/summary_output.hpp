#ifndef DERIVED_SUMMARY_OUTPUT_HPP_
#define DERIVED_SUMMARY_OUTPUT_HPP_

#include <memory>
#include <string>

#include "Kokkos_Random.hpp"

#include <parthenon/driver.hpp>
#include <parthenon/package.hpp>

using namespace parthenon::driver::prelude;
using namespace parthenon::package::prelude;
using namespace parthenon;


enum class SummaryOperation {max, min, sum, sqsum, mean, sqmean};

//copied largely from particle_leapfrog example.
class SummaryOutput : public OutputType {
    public:
     SummaryOutput(const OutputParameters &oparams, ParameterInput *pin);
     void WriteOutputFile(Mesh *pm, ParameterInput *pin, SimTime *tm,
                          const SignalHandler::OutputSignal signal) override;

    private:
    std::string prefix_; // output file prefix (block specific)
};

struct SummaryValue {
    std::string variable;
    int component;
    SummaryOperation op;
    parthenon::Real value;
};

#endif // DERIVED_SUMMARY_OUTPUT_HPP_