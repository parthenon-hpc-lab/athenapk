#ifndef ENERGY_TRANSFER_TRANSFER_OUTPUT_HPP_
#define ENERGY_TRANSFER_TRANSFER_OUTPUT_HPP_

#include <memory>
#include <string>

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

//copied largely from particle_leapfrog example.
class TransferOutput : public OutputType {
    public:
     TransferOutput(const OutputParameters &oparams, ParameterInput *pin);
     void WriteOutputFile(Mesh *pm, ParameterInput *pin, SimTime *tm,
                          const SignalHandler::OutputSignal signal) override;

    private:
    std::string prefix_; // output file prefix (block specific)
    energy_transfer::ShellTransferConfig cfg_;

};

#endif // ENERGY_TRANSFER_TRANSFER_OUTPUT_HPP_