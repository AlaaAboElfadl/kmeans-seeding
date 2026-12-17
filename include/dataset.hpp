#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace km {

struct Dataset {
    std::size_t n = 0;
    std::size_t d = 0;
    std::vector<double> data; // Row-major flat array of length n * d
    std::string name;

    const double* point(std::size_t i) const noexcept {
        return data.data() + i * d;
    }

    double* point(std::size_t i) noexcept {
        return data.data() + i * d;
    }
};

// Loads binary dataset format:
//   uint32_t n
//   uint32_t d
//   double[n * d] (row-major, IEEE-754 little-endian)
Dataset load_binary_dataset(const std::string& path);

// Saves dataset in binary format.
void save_binary_dataset(const std::string& path, const Dataset& ds);

// Generates synthetic Gaussian mixture dataset (deterministic given seed).
// mode: "separated", "overlapping", "imbalanced"
Dataset generate_synthetic_gaussian(
    std::size_t n,
    std::size_t d,
    std::size_t true_k,
    const std::string& mode,
    std::uint64_t seed
);

// Returns current process peak resident set size (RSS) in KiB.
std::uint64_t get_peak_memory_kb();

} // namespace km
