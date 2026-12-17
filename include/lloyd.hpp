#pragma once

#include "dataset.hpp"
#include "metrics.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace km {

struct LloydConfig {
    std::size_t max_iter = 300;
    double tol = 1e-6; // Stop when relative SSE improvement < tol (0.0 => exact convergence)
    int threads = 1;
};

struct LloydResult {
    std::vector<double> centers;
    std::vector<std::size_t> labels;
    double initial_sse = 0.0;
    double final_sse = 0.0;
    double lloyd_time_ms = 0.0;
    std::size_t iterations = 0;
    std::uint64_t distance_evals = 0;
};

// Standard Lloyd's algorithm (exact assignment + centroid update).
LloydResult run_lloyd_standard(
    const Dataset& ds,
    const std::vector<double>& init_centers,
    std::size_t k,
    const LloydConfig& cfg
);

// Elkan's triangle-inequality accelerated Lloyd's algorithm (exact same clustering,
// significantly fewer distance evaluations).
LloydResult run_lloyd_elkan(
    const Dataset& ds,
    const std::vector<double>& init_centers,
    std::size_t k,
    const LloydConfig& cfg
);

// Equal-Time-Budget Multi-Start Random baseline:
// Repeatedly runs Random seeding + Lloyd's until time_budget_ms expires (at least 1 run),
// returning the lowest-SSE result achieved within the budget.
RunResult run_multi_random_budget(
    const Dataset& ds,
    std::size_t k,
    std::uint64_t base_seed,
    double time_budget_ms,
    const std::string& lloyd_variant,
    const LloydConfig& lloyd_cfg
);

} // namespace km
