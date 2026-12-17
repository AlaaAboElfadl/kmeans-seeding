#pragma once

#include "dataset.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace km {

// Squared Euclidean distance between two d-dimensional vectors.
// Uses AVX2+FMA vectorization when available (4 doubles/cycle, 2-way unrolled),
// falling back to a 4-way unrolled portable scalar loop.
inline double sq_dist(const double* __restrict a, const double* __restrict b, std::size_t d) noexcept {
    std::size_t j = 0;
#ifdef __AVX2__
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    for (; j + 8 <= d; j += 8) {
        const __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(a + j), _mm256_loadu_pd(b + j));
        const __m256d d1 = _mm256_sub_pd(_mm256_loadu_pd(a + j + 4), _mm256_loadu_pd(b + j + 4));
#ifdef __FMA__
        acc0 = _mm256_fmadd_pd(d0, d0, acc0);
        acc1 = _mm256_fmadd_pd(d1, d1, acc1);
#else
        acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(d0, d0));
        acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(d1, d1));
#endif
    }
    for (; j + 4 <= d; j += 4) {
        const __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(a + j), _mm256_loadu_pd(b + j));
#ifdef __FMA__
        acc0 = _mm256_fmadd_pd(d0, d0, acc0);
#else
        acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(d0, d0));
#endif
    }
    acc0 = _mm256_add_pd(acc0, acc1);
    const __m128d lo = _mm256_castpd256_pd128(acc0);
    const __m128d hi = _mm256_extractf128_pd(acc0, 1);
    const __m128d sum2 = _mm_add_pd(lo, hi);
    double sum = _mm_cvtsd_f64(sum2) + _mm_cvtsd_f64(_mm_unpackhi_pd(sum2, sum2));
    for (; j < d; ++j) {
        const double diff = a[j] - b[j];
        sum += diff * diff;
    }
    return sum;
#else
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    for (; j + 4 <= d; j += 4) {
        const double d0 = a[j] - b[j];
        const double d1 = a[j + 1] - b[j + 1];
        const double d2 = a[j + 2] - b[j + 2];
        const double d3 = a[j + 3] - b[j + 3];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }
    double sum = (s0 + s1) + (s2 + s3);
    for (; j < d; ++j) {
        const double diff = a[j] - b[j];
        sum += diff * diff;
    }
    return sum;
#endif
}

struct SeedingResult {
    std::vector<double> centers; // Flat row-major k * d
    double seeding_time_ms = 0.0;
    std::uint64_t distance_evals = 0;
    std::size_t num_candidates = 0; // Useful for k-means|| diagnostics
};

struct RunResult {
    std::string dataset;
    std::string algorithm;
    std::string lloyd_variant;
    std::size_t n = 0;
    std::size_t d = 0;
    std::size_t k = 0;
    std::uint64_t seed = 0;
    int threads = 1;
    int rounds = 0;
    double oversampling = 0.0;

    double seeding_time_ms = 0.0;
    double lloyd_time_ms = 0.0;
    double total_time_ms = 0.0;

    double initial_sse = 0.0;
    double final_sse = 0.0;
    std::size_t iterations = 0;
    std::uint64_t seeding_dist_evals = 0;
    std::uint64_t lloyd_dist_evals = 0;
    std::uint64_t total_dist_evals = 0;
    std::size_t num_candidates = 0;
    std::uint64_t peak_memory_kb = 0;
};

// Computes exact SSE for a given set of centers (k * d flat array).
inline double compute_sse(const Dataset& ds, const std::vector<double>& centers, std::size_t k) {
    double total = 0.0;
    for (std::size_t i = 0; i < ds.n; ++i) {
        const double* x = ds.point(i);
        double best = std::numeric_limits<double>::infinity();
        for (std::size_t c = 0; c < k; ++c) {
            const double dist = sq_dist(x, centers.data() + c * ds.d, ds.d);
            if (dist < best) best = dist;
        }
        total += best;
    }
    return total;
}

} // namespace km
