#include "dataset.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

namespace km {

Dataset load_binary_dataset(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open dataset file: " + path);
    }

    std::uint32_t n32 = 0;
    std::uint32_t d32 = 0;
    in.read(reinterpret_cast<char*>(&n32), sizeof(n32));
    in.read(reinterpret_cast<char*>(&d32), sizeof(d32));
    if (!in || n32 == 0 || d32 == 0) {
        throw std::runtime_error("Invalid dataset header in: " + path);
    }

    Dataset ds;
    ds.n = static_cast<std::size_t>(n32);
    ds.d = static_cast<std::size_t>(d32);
    ds.name = std::filesystem::path(path).stem().string();
    ds.data.resize(ds.n * ds.d);

    in.read(reinterpret_cast<char*>(ds.data.data()),
            static_cast<std::streamsize>(ds.data.size() * sizeof(double)));
    if (!in) {
        throw std::runtime_error("Truncated dataset payload in: " + path);
    }
    return ds;
}

void save_binary_dataset(const std::string& path, const Dataset& ds) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Failed to write dataset file: " + path);
    }
    const std::uint32_t n32 = static_cast<std::uint32_t>(ds.n);
    const std::uint32_t d32 = static_cast<std::uint32_t>(ds.d);
    out.write(reinterpret_cast<const char*>(&n32), sizeof(n32));
    out.write(reinterpret_cast<const char*>(&d32), sizeof(d32));
    out.write(reinterpret_cast<const char*>(ds.data.data()),
              static_cast<std::streamsize>(ds.data.size() * sizeof(double)));
    if (!out) {
        throw std::runtime_error("Write failed for dataset file: " + path);
    }
}

Dataset generate_synthetic_gaussian(
    std::size_t n,
    std::size_t d,
    std::size_t true_k,
    const std::string& mode,
    std::uint64_t seed
) {
    if (n == 0 || d == 0 || true_k == 0 || true_k > n) {
        throw std::invalid_argument("Invalid synthetic dataset parameters.");
    }

    std::mt19937_64 rng(seed);

    double center_spread = 50.0;
    double cluster_std = 1.0;
    if (mode == "separated") {
        center_spread = 60.0;
        cluster_std = 1.0;
    } else if (mode == "overlapping") {
        center_spread = 8.0;
        cluster_std = 3.5;
    } else if (mode == "imbalanced") {
        center_spread = 80.0;
        cluster_std = 1.0;
    } else {
        throw std::invalid_argument("Unknown synthetic mode: " + mode);
    }

    // Generate true cluster centers
    std::uniform_real_distribution<double> center_dist(-center_spread, center_spread);
    std::vector<double> true_centers(true_k * d);
    for (double& v : true_centers) {
        v = center_dist(rng);
    }

    // Cluster weights (Zipf-like heavy imbalance for "imbalanced", uniform otherwise)
    std::vector<double> cluster_weights(true_k, 1.0);
    if (mode == "imbalanced") {
        for (std::size_t c = 0; c < true_k; ++c) {
            // Power-law decay: largest cluster has ~100x more points than smallest
            cluster_weights[c] = 1.0 / std::pow(static_cast<double>(c + 1), 1.5);
        }
    }
    std::discrete_distribution<std::size_t> cluster_picker(
        cluster_weights.begin(), cluster_weights.end());

    std::normal_distribution<double> noise(0.0, cluster_std);

    Dataset ds;
    ds.n = n;
    ds.d = d;
    ds.name = "synth_" + mode + "_n" + std::to_string(n) + "_d" + std::to_string(d) +
              "_k" + std::to_string(true_k);
    ds.data.resize(n * d);

    for (std::size_t i = 0; i < n; ++i) {
        // Ensure every true cluster gets at least 1 point
        const std::size_t c = (i < true_k) ? i : cluster_picker(rng);
        const double* center = true_centers.data() + c * d;
        double* dst = ds.point(i);
        for (std::size_t j = 0; j < d; ++j) {
            dst[j] = center[j] + noise(rng);
        }
    }

    return ds;
}

std::uint64_t get_peak_memory_kb() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return static_cast<std::uint64_t>(pmc.PeakWorkingSetSize / 1024);
    }
    return 0;
#else
    struct rusage usage {};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
#ifdef __APPLE__
        return static_cast<std::uint64_t>(usage.ru_maxrss / 1024);
#else
        return static_cast<std::uint64_t>(usage.ru_maxrss);
#endif
    }
    return 0;
#endif
}

} // namespace km
