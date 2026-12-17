#pragma once

#include "dataset.hpp"
#include "metrics.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace km {

struct SeedingConfig {
    std::size_t k = 10;
    std::uint64_t seed = 42;
    int threads = 1;
    // k-means|| specific parameters
    int rounds = 5;
    double oversampling_factor = 2.0; // l = oversampling_factor * k
    // Greedy k-means++ specific parameter (0 => default 2 + floor(ln(k)))
    std::size_t n_local_trials = 0;
};

// 1. Uniform Random (Forgy) seeding without replacement in O(k) time.
SeedingResult seed_random(const Dataset& ds, const SeedingConfig& cfg);

// 2. Classic k-means++ (Arthur & Vassilvitskii, 2007).
SeedingResult seed_kmeans_pp(const Dataset& ds, const SeedingConfig& cfg);

// 3. Greedy k-means++ (Arthur & Vassilvitskii / scikit-learn local-trials variant).
SeedingResult seed_greedy_kmeans_pp(const Dataset& ds, const SeedingConfig& cfg);

// 4. Scalable k-means++ / k-means|| (Bahmani et al., 2012), with OpenMP parallelism
//    and incremental nearest-candidate tracking for O(n) weight computation.
SeedingResult seed_kmeans_parallel(const Dataset& ds, const SeedingConfig& cfg);

// Weighted k-means++ helper (used in final reduction step of k-means||).
std::vector<double> weighted_kmeans_pp(
    const double* points,
    const std::vector<double>& weights,
    std::size_t m,
    std::size_t d,
    std::size_t k,
    std::uint64_t seed,
    std::uint64_t& dist_evals
);

} // namespace km
