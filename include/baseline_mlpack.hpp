#pragma once

#include "dataset.hpp"
#include "metrics.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace km {

// Runs mlpack's state-of-the-art C++ KMeans baseline (KMeansPlusPlusInitialization
// or FixedKMeansPlusPlusInit + NaiveKMeans / ElkanKMeans), compiled with the exact
// same compiler and flags as our implementations.
// mode:
//   "mlpack_kpp_lloyd"       - stock mlpack 4.8.0 KMeans++ + NaiveKMeans
//   "mlpack_kpp_elkan"       - stock mlpack 4.8.0 KMeans++ + ElkanKMeans
//   "mlpack_fixed_kpp_lloyd" - bug-fixed KMeans++ init + mlpack NaiveKMeans
//   "mlpack_fixed_kpp_elkan" - bug-fixed KMeans++ init + mlpack ElkanKMeans
//   "mlpack_random_lloyd"    - stock mlpack SampleInitialization + NaiveKMeans
RunResult run_mlpack_baseline(
    const Dataset& ds,
    std::size_t k,
    std::uint64_t seed,
    std::size_t max_iter,
    const std::string& mode
);

bool has_mlpack_support() noexcept;

} // namespace km
