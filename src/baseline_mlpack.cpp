#include "baseline_mlpack.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#ifdef HAVE_MLPACK
#include <armadillo>
#include <mlpack/core.hpp>
#include <mlpack/methods/kmeans.hpp>

namespace {

// Corrected KMeans++ initialization policy for mlpack 4.8.0.
// Fixes two upstream bugs in mlpack/methods/kmeans/kmeans_plus_plus_initialization.hpp:
//   1. Line 102-103 divided pointer difference (elem - distribution.begin()) by sizeof(double),
//      restricting all sampled centers to the first 1/8th of the dataset.
//   2. Lines 77-88 recomputed distances to all previous centers in O(n * k^2 * d) instead
//      of incremental min updates in O(n * k * d).
class FixedKMeansPlusPlusInit {
public:
    FixedKMeansPlusPlusInit() = default;

    template <typename MatType>
    inline static void Cluster(const MatType& data, const std::size_t clusters, arma::mat& centroids) {
        centroids.set_size(data.n_rows, clusters);
        const std::size_t n = data.n_cols;

        const std::size_t firstPoint = mlpack::RandInt(0, n);
        centroids.col(0) = data.col(firstPoint);

        arma::vec minDist(n);
        for (std::size_t p = 0; p < n; ++p) {
            minDist[p] = mlpack::SquaredEuclideanDistance::Evaluate(data.col(p), centroids.col(0));
        }

        arma::vec cdf(n);
        for (std::size_t i = 1; i < clusters; ++i) {
            const double total = arma::accu(minDist);
            std::size_t position = 0;
            if (total > 0.0) {
                double running = 0.0;
                for (std::size_t p = 0; p < n; ++p) {
                    running += minDist[p];
                    cdf[p] = running;
                }
                const double sampleValue = mlpack::Random() * total;
                const double* elem = std::lower_bound(cdf.begin(), cdf.end(), sampleValue);
                // Pointer subtraction already yields element index (do NOT divide by sizeof(double)!)
                position = static_cast<std::size_t>(
                    std::min<std::ptrdiff_t>(elem - cdf.begin(), static_cast<std::ptrdiff_t>(n - 1)));
            } else {
                position = mlpack::RandInt(0, n);
            }

            centroids.col(i) = data.col(position);

            if (i + 1 < clusters) {
                for (std::size_t p = 0; p < n; ++p) {
                    const double dist = mlpack::SquaredEuclideanDistance::Evaluate(
                        data.col(p), centroids.col(i));
                    if (dist < minDist[p]) {
                        minDist[p] = dist;
                    }
                }
            }
        }
    }
};

} // namespace
#endif

namespace km {

bool has_mlpack_support() noexcept {
#ifdef HAVE_MLPACK
    return true;
#else
    return false;
#endif
}

RunResult run_mlpack_baseline(
    const Dataset& ds,
    std::size_t k,
    std::uint64_t seed,
    std::size_t max_iter,
    const std::string& mode
) {
#ifndef HAVE_MLPACK
    (void)ds;
    (void)k;
    (void)seed;
    (void)max_iter;
    (void)mode;
    throw std::runtime_error("mlpack baseline was not enabled at compile time.");
#else
    using Clock = std::chrono::steady_clock;

    // mlpack stores data column-major: d rows x n columns.
    // Conversion is done BEFORE timing so I/O & layout conversion are excluded.
    arma::mat arma_data(ds.d, ds.n);
    for (std::size_t i = 0; i < ds.n; ++i) {
        std::memcpy(arma_data.colptr(i), ds.point(i), ds.d * sizeof(double));
    }

    mlpack::RandomSeed(static_cast<std::size_t>(seed));
    arma::Row<std::size_t> assignments;
    arma::mat centroids;

    const auto t0 = Clock::now();
    if (mode == "mlpack_kpp_lloyd") {
        mlpack::KMeans<
            mlpack::EuclideanDistance,
            mlpack::KMeansPlusPlusInitialization,
            mlpack::MaxVarianceNewCluster,
            mlpack::NaiveKMeans>
            kmeans(max_iter);
        kmeans.Cluster(arma_data, k, assignments, centroids);
    } else if (mode == "mlpack_kpp_elkan") {
        mlpack::KMeans<
            mlpack::EuclideanDistance,
            mlpack::KMeansPlusPlusInitialization,
            mlpack::MaxVarianceNewCluster,
            mlpack::ElkanKMeans>
            kmeans(max_iter);
        kmeans.Cluster(arma_data, k, assignments, centroids);
    } else if (mode == "mlpack_fixed_kpp_lloyd") {
        mlpack::KMeans<
            mlpack::EuclideanDistance,
            FixedKMeansPlusPlusInit,
            mlpack::MaxVarianceNewCluster,
            mlpack::NaiveKMeans>
            kmeans(max_iter);
        kmeans.Cluster(arma_data, k, assignments, centroids);
    } else if (mode == "mlpack_fixed_kpp_elkan") {
        mlpack::KMeans<
            mlpack::EuclideanDistance,
            FixedKMeansPlusPlusInit,
            mlpack::MaxVarianceNewCluster,
            mlpack::ElkanKMeans>
            kmeans(max_iter);
        kmeans.Cluster(arma_data, k, assignments, centroids);
    } else if (mode == "mlpack_random_lloyd") {
        mlpack::KMeans<
            mlpack::EuclideanDistance,
            mlpack::SampleInitialization,
            mlpack::MaxVarianceNewCluster,
            mlpack::NaiveKMeans>
            kmeans(max_iter);
        kmeans.Cluster(arma_data, k, assignments, centroids);
    } else {
        throw std::invalid_argument("Unknown mlpack mode: " + mode);
    }
    const auto t1 = Clock::now();

    std::vector<double> flat_centers(k * ds.d);
    for (std::size_t c = 0; c < k; ++c) {
        std::memcpy(flat_centers.data() + c * ds.d, centroids.colptr(c), ds.d * sizeof(double));
    }

    RunResult res;
    res.dataset = ds.name;
    res.algorithm = mode;
    res.lloyd_variant = (mode.find("elkan") != std::string::npos) ? "mlpack_elkan" : "mlpack_naive";
    res.n = ds.n;
    res.d = ds.d;
    res.k = k;
    res.seed = seed;
    res.threads = 1;
    res.seeding_time_ms = 0.0;
    res.lloyd_time_ms = 0.0;
    res.total_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.initial_sse = 0.0;
    res.final_sse = compute_sse(ds, flat_centers, k);
    res.iterations = 0;
    res.peak_memory_kb = get_peak_memory_kb();
    return res;
#endif
}

} // namespace km
