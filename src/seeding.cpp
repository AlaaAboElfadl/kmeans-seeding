#include "seeding.hpp"
#include "parallel.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <unordered_set>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace km {

namespace {

using Clock = std::chrono::steady_clock;

inline double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

inline void copy_point(double* dst, const double* src, std::size_t d) noexcept {
    std::memcpy(dst, src, d * sizeof(double));
}

// Samples one index from [0, n) with probability proportional to weights[i].
// Assumes total_weight > 0.0 and weights[i] >= 0.0.
std::size_t sample_proportional(
    const std::vector<double>& weights,
    double total_weight,
    std::mt19937_64& rng
) {
    std::uniform_real_distribution<double> uni(0.0, total_weight);
    const double target = uni(rng);
    double cumsum = 0.0;
    std::size_t last_positive = 0;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        const double w = weights[i];
        if (w > 0.0) {
            last_positive = i;
            cumsum += w;
            if (cumsum >= target) {
                return i;
            }
        }
    }
    return last_positive;
}

} // namespace

// -----------------------------------------------------------------------------
// 1. Uniform Random (Forgy) Seeding — Floyd's O(k) algorithm without replacement
// -----------------------------------------------------------------------------
SeedingResult seed_random(const Dataset& ds, const SeedingConfig& cfg) {
    if (cfg.k == 0 || cfg.k > ds.n) {
        throw std::invalid_argument("Invalid k for seed_random.");
    }

    const auto t0 = Clock::now();
    std::mt19937_64 rng(cfg.seed);

    std::unordered_set<std::size_t> chosen;
    chosen.reserve(cfg.k * 2);
    std::vector<std::size_t> indices;
    indices.reserve(cfg.k);

    for (std::size_t j = ds.n - cfg.k; j < ds.n; ++j) {
        std::uniform_int_distribution<std::size_t> dist(0, j);
        std::size_t pick = dist(rng);
        if (!chosen.insert(pick).second) {
            pick = j;
            chosen.insert(pick);
        }
        indices.push_back(pick);
    }

    SeedingResult res;
    res.centers.resize(cfg.k * ds.d);
    for (std::size_t c = 0; c < cfg.k; ++c) {
        copy_point(res.centers.data() + c * ds.d, ds.point(indices[c]), ds.d);
    }
    res.distance_evals = 0;
    res.num_candidates = cfg.k;
    res.seeding_time_ms = elapsed_ms(t0, Clock::now());
    return res;
}

// -----------------------------------------------------------------------------
// 2. Classic k-means++ (Arthur & Vassilvitskii, 2007)
// -----------------------------------------------------------------------------
SeedingResult seed_kmeans_pp(const Dataset& ds, const SeedingConfig& cfg) {
    if (cfg.k == 0 || cfg.k > ds.n) {
        throw std::invalid_argument("Invalid k for seed_kmeans_pp.");
    }

    const auto t0 = Clock::now();
    std::mt19937_64 rng(cfg.seed);
    std::uniform_int_distribution<std::size_t> uni_idx(0, ds.n - 1);

    SeedingResult res;
    res.centers.resize(cfg.k * ds.d);

    const std::size_t first = uni_idx(rng);
    copy_point(res.centers.data(), ds.point(first), ds.d);

    std::vector<double> min_sq_dist(ds.n);
    double total_pot = 0.0;
    std::uint64_t dist_evals = 0;

    const double* c0 = res.centers.data();
    const int threads = std::max(1, cfg.threads);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+ : total_pot) num_threads(threads) if (threads > 1)
    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(ds.n); ++i) {
        const double dist = sq_dist(ds.point(static_cast<std::size_t>(i)), c0, ds.d);
        min_sq_dist[static_cast<std::size_t>(i)] = dist;
        total_pot += dist;
    }
#else
    {
        std::vector<double> partial(static_cast<std::size_t>(threads), 0.0);
        parallel_for_chunks(ds.n, threads, [&](int tid, std::size_t b, std::size_t e) {
            double lp = 0.0;
            for (std::size_t idx = b; idx < e; ++idx) {
                const double dist = sq_dist(ds.point(idx), c0, ds.d);
                min_sq_dist[idx] = dist;
                lp += dist;
            }
            partial[static_cast<std::size_t>(tid)] = lp;
        });
        for (double v : partial) total_pot += v;
    }
#endif
    dist_evals += ds.n;

    for (std::size_t c = 1; c < cfg.k; ++c) {
        std::size_t chosen = 0;
        if (total_pot > 0.0) {
            chosen = sample_proportional(min_sq_dist, total_pot, rng);
        } else {
            chosen = uni_idx(rng);
        }

        double* new_center = res.centers.data() + c * ds.d;
        copy_point(new_center, ds.point(chosen), ds.d);

        if (c + 1 < cfg.k) {
            double next_pot = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+ : next_pot) num_threads(threads) if (threads > 1)
            for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(ds.n); ++i) {
                const std::size_t idx = static_cast<std::size_t>(i);
                const double dist = sq_dist(ds.point(idx), new_center, ds.d);
                if (dist < min_sq_dist[idx]) {
                    min_sq_dist[idx] = dist;
                }
                next_pot += min_sq_dist[idx];
            }
#else
            {
                std::vector<double> partial(static_cast<std::size_t>(threads), 0.0);
                parallel_for_chunks(ds.n, threads, [&](int tid, std::size_t b, std::size_t e) {
                    double lp = 0.0;
                    for (std::size_t idx = b; idx < e; ++idx) {
                        const double dist = sq_dist(ds.point(idx), new_center, ds.d);
                        if (dist < min_sq_dist[idx]) {
                            min_sq_dist[idx] = dist;
                        }
                        lp += min_sq_dist[idx];
                    }
                    partial[static_cast<std::size_t>(tid)] = lp;
                });
                for (double v : partial) next_pot += v;
            }
#endif
            total_pot = next_pot;
            dist_evals += ds.n;
        }
    }

    res.distance_evals = dist_evals;
    res.num_candidates = cfg.k;
    res.seeding_time_ms = elapsed_ms(t0, Clock::now());
    return res;
}

// -----------------------------------------------------------------------------
// 3. Greedy k-means++ (local trials = 2 + floor(ln(k)), scikit-learn style)
// -----------------------------------------------------------------------------
SeedingResult seed_greedy_kmeans_pp(const Dataset& ds, const SeedingConfig& cfg) {
    if (cfg.k == 0 || cfg.k > ds.n) {
        throw std::invalid_argument("Invalid k for seed_greedy_kmeans_pp.");
    }

    const auto t0 = Clock::now();
    std::mt19937_64 rng(cfg.seed);
    std::uniform_int_distribution<std::size_t> uni_idx(0, ds.n - 1);

    const std::size_t n_trials = (cfg.n_local_trials > 0)
        ? cfg.n_local_trials
        : static_cast<std::size_t>(2 + static_cast<int>(std::floor(std::log(static_cast<double>(cfg.k)))));

    SeedingResult res;
    res.centers.resize(cfg.k * ds.d);

    const std::size_t first = uni_idx(rng);
    copy_point(res.centers.data(), ds.point(first), ds.d);

    std::vector<double> min_sq_dist(ds.n);
    std::vector<double> best_cand_dist(ds.n);
    std::vector<double> trial_dist(ds.n);
    double total_pot = 0.0;
    std::uint64_t dist_evals = 0;

    const double* c0 = res.centers.data();
    const int threads = std::max(1, cfg.threads);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+ : total_pot) num_threads(threads) if (threads > 1)
    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(ds.n); ++i) {
        const double dist = sq_dist(ds.point(static_cast<std::size_t>(i)), c0, ds.d);
        min_sq_dist[static_cast<std::size_t>(i)] = dist;
        total_pot += dist;
    }
#else
    {
        std::vector<double> partial(static_cast<std::size_t>(threads), 0.0);
        parallel_for_chunks(ds.n, threads, [&](int tid, std::size_t b, std::size_t e) {
            double lp = 0.0;
            for (std::size_t idx = b; idx < e; ++idx) {
                const double dist = sq_dist(ds.point(idx), c0, ds.d);
                min_sq_dist[idx] = dist;
                lp += dist;
            }
            partial[static_cast<std::size_t>(tid)] = lp;
        });
        for (double v : partial) total_pot += v;
    }
#endif
    dist_evals += ds.n;

    std::vector<std::size_t> candidates(n_trials);
    for (std::size_t c = 1; c < cfg.k; ++c) {
        // Draw n_trials candidates independently proportional to min_sq_dist
        for (std::size_t t = 0; t < n_trials; ++t) {
            if (total_pot > 0.0) {
                candidates[t] = sample_proportional(min_sq_dist, total_pot, rng);
            } else {
                candidates[t] = uni_idx(rng);
            }
        }

        double best_pot = std::numeric_limits<double>::infinity();
        std::size_t best_cand = candidates[0];

        for (std::size_t t = 0; t < n_trials; ++t) {
            const double* cand_ptr = ds.point(candidates[t]);
            double cand_pot = 0.0;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+ : cand_pot) num_threads(threads) if (threads > 1)
            for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(ds.n); ++i) {
                const std::size_t idx = static_cast<std::size_t>(i);
                const double dist = sq_dist(ds.point(idx), cand_ptr, ds.d);
                const double m = (dist < min_sq_dist[idx]) ? dist : min_sq_dist[idx];
                trial_dist[idx] = m;
                cand_pot += m;
            }
#else
            {
                std::vector<double> partial(static_cast<std::size_t>(threads), 0.0);
                parallel_for_chunks(ds.n, threads, [&](int tid, std::size_t b, std::size_t e) {
                    double lp = 0.0;
                    for (std::size_t idx = b; idx < e; ++idx) {
                        const double dist = sq_dist(ds.point(idx), cand_ptr, ds.d);
                        const double m = (dist < min_sq_dist[idx]) ? dist : min_sq_dist[idx];
                        trial_dist[idx] = m;
                        lp += m;
                    }
                    partial[static_cast<std::size_t>(tid)] = lp;
                });
                for (double v : partial) cand_pot += v;
            }
#endif
            dist_evals += ds.n;

            if (cand_pot < best_pot) {
                best_pot = cand_pot;
                best_cand = candidates[t];
                best_cand_dist.swap(trial_dist);
            }
        }

        copy_point(res.centers.data() + c * ds.d, ds.point(best_cand), ds.d);
        min_sq_dist.swap(best_cand_dist);
        total_pot = best_pot;
    }

    res.distance_evals = dist_evals;
    res.num_candidates = cfg.k;
    res.seeding_time_ms = elapsed_ms(t0, Clock::now());
    return res;
}

// -----------------------------------------------------------------------------
// Weighted k-means++ helper (reduces m weighted candidates down to k centers)
// -----------------------------------------------------------------------------
std::vector<double> weighted_kmeans_pp(
    const double* points,
    const std::vector<double>& weights,
    std::size_t m,
    std::size_t d,
    std::size_t k,
    std::uint64_t seed,
    std::uint64_t& dist_evals
) {
    if (k == 0 || m == 0 || k > m) {
        throw std::invalid_argument("Invalid dimensions for weighted_kmeans_pp.");
    }

    std::mt19937_64 rng(seed);
    std::vector<double> centers(k * d);

    // Choose 1st center proportional to weights
    double sum_w = 0.0;
    for (double w : weights) sum_w += w;
    std::size_t first = 0;
    if (sum_w > 0.0) {
        first = sample_proportional(weights, sum_w, rng);
    } else {
        std::uniform_int_distribution<std::size_t> uni(0, m - 1);
        first = uni(rng);
    }
    copy_point(centers.data(), points + first * d, d);

    std::vector<double> min_sq_dist(m);
    std::vector<double> weighted_sq_dist(m);
    double total_pot = 0.0;

    for (std::size_t i = 0; i < m; ++i) {
        const double dist = sq_dist(points + i * d, centers.data(), d);
        min_sq_dist[i] = dist;
        weighted_sq_dist[i] = weights[i] * dist;
        total_pot += weighted_sq_dist[i];
    }
    dist_evals += m;

    std::uniform_int_distribution<std::size_t> uni_m(0, m - 1);
    for (std::size_t c = 1; c < k; ++c) {
        std::size_t chosen = 0;
        if (total_pot > 0.0) {
            chosen = sample_proportional(weighted_sq_dist, total_pot, rng);
        } else {
            chosen = uni_m(rng);
        }

        double* new_center = centers.data() + c * d;
        copy_point(new_center, points + chosen * d, d);

        if (c + 1 < k) {
            double next_pot = 0.0;
            for (std::size_t i = 0; i < m; ++i) {
                const double dist = sq_dist(points + i * d, new_center, d);
                if (dist < min_sq_dist[i]) {
                    min_sq_dist[i] = dist;
                    weighted_sq_dist[i] = weights[i] * dist;
                }
                next_pot += weighted_sq_dist[i];
            }
            total_pot = next_pot;
            dist_evals += m;
        }
    }

    return centers;
}

// -----------------------------------------------------------------------------
// 4. Scalable k-means++ / k-means|| (Bahmani et al., 2012)
//    Features:
//      - OpenMP parallel sampling with deterministic per-thread RNG seeding
//      - Incremental nearest-candidate tracking so weight computation is O(n)
//        with zero extra distance evaluations!
// -----------------------------------------------------------------------------
SeedingResult seed_kmeans_parallel(const Dataset& ds, const SeedingConfig& cfg) {
    if (cfg.k == 0 || cfg.k > ds.n) {
        throw std::invalid_argument("Invalid k for seed_kmeans_parallel.");
    }
    if (cfg.rounds < 1 || cfg.oversampling_factor <= 0.0) {
        throw std::invalid_argument("Invalid k-means|| parameters (rounds/oversampling).");
    }

    const auto t0 = Clock::now();
    std::mt19937_64 master_rng(cfg.seed);
    std::uniform_int_distribution<std::size_t> uni_idx(0, ds.n - 1);

    const int threads = std::max(1, cfg.threads);
    const double l_param = cfg.oversampling_factor * static_cast<double>(cfg.k);

    std::vector<std::size_t> cand_indices;
    cand_indices.reserve(static_cast<std::size_t>(cfg.rounds * l_param) + 16);

    const std::size_t first = uni_idx(master_rng);
    cand_indices.push_back(first);

    std::vector<double> min_sq_dist(ds.n);
    std::vector<std::size_t> nearest_cand(ds.n, 0);
    double phi = 0.0;
    std::uint64_t dist_evals = 0;

    const double* c0 = ds.point(first);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+ : phi) num_threads(threads) if (threads > 1)
    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(ds.n); ++i) {
        const std::size_t idx = static_cast<std::size_t>(i);
        const double dist = sq_dist(ds.point(idx), c0, ds.d);
        min_sq_dist[idx] = dist;
        phi += dist;
    }
#else
    {
        std::vector<double> partial(static_cast<std::size_t>(threads), 0.0);
        parallel_for_chunks(ds.n, threads, [&](int tid, std::size_t b, std::size_t e) {
            double lp = 0.0;
            for (std::size_t idx = b; idx < e; ++idx) {
                const double dist = sq_dist(ds.point(idx), c0, ds.d);
                min_sq_dist[idx] = dist;
                lp += dist;
            }
            partial[static_cast<std::size_t>(tid)] = lp;
        });
        for (double v : partial) phi += v;
    }
#endif
    dist_evals += ds.n;

    // r rounds of independent oversampling
    for (int round = 0; round < cfg.rounds; ++round) {
        if (phi <= 0.0) {
            break;
        }

        const double scale = l_param / phi;
        std::vector<std::size_t> new_cands;

        if (threads > 1) {
            std::vector<std::vector<std::size_t>> thread_cands(static_cast<std::size_t>(threads));
#ifdef _OPENMP
#pragma omp parallel num_threads(threads)
            {
                const int tid = omp_get_thread_num();
                std::mt19937_64 local_rng(
                    cfg.seed ^ (0x9e3779b97f4a7c15ULL * static_cast<std::uint64_t>(round + 1)) ^
                    (0xbf58476d1ce4e5b9ULL * static_cast<std::uint64_t>(tid + 1)));
                std::uniform_real_distribution<double> u01(0.0, 1.0);
                auto& local_buf = thread_cands[static_cast<std::size_t>(tid)];

#pragma omp for schedule(static)
                for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(ds.n); ++i) {
                    const std::size_t idx = static_cast<std::size_t>(i);
                    const double p = min_sq_dist[idx] * scale;
                    if (p >= 1.0 || u01(local_rng) < p) {
                        local_buf.push_back(idx);
                    }
                }
            }
#else
            parallel_for_chunks(ds.n, threads, [&](int tid, std::size_t b, std::size_t e) {
                std::mt19937_64 local_rng(
                    cfg.seed ^ (0x9e3779b97f4a7c15ULL * static_cast<std::uint64_t>(round + 1)) ^
                    (0xbf58476d1ce4e5b9ULL * static_cast<std::uint64_t>(tid + 1)));
                std::uniform_real_distribution<double> u01(0.0, 1.0);
                auto& local_buf = thread_cands[static_cast<std::size_t>(tid)];
                for (std::size_t idx = b; idx < e; ++idx) {
                    const double p = min_sq_dist[idx] * scale;
                    if (p >= 1.0 || u01(local_rng) < p) {
                        local_buf.push_back(idx);
                    }
                }
            });
#endif
            for (const auto& buf : thread_cands) {
                new_cands.insert(new_cands.end(), buf.begin(), buf.end());
            }
        } else {
            std::mt19937_64 local_rng(
                cfg.seed ^ (0x9e3779b97f4a7c15ULL * static_cast<std::uint64_t>(round + 1)));
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            for (std::size_t i = 0; i < ds.n; ++i) {
                const double p = min_sq_dist[i] * scale;
                if (p >= 1.0 || u01(local_rng) < p) {
                    new_cands.push_back(i);
                }
            }
        }

        if (new_cands.empty()) {
            continue;
        }

        const std::size_t base_cand_id = cand_indices.size();
        cand_indices.insert(cand_indices.end(), new_cands.begin(), new_cands.end());

        // Pack new candidate coordinates contiguously for cache-friendly distance updates
        const std::size_t m_new = new_cands.size();
        std::vector<double> new_coords(m_new * ds.d);
        for (std::size_t j = 0; j < m_new; ++j) {
            copy_point(new_coords.data() + j * ds.d, ds.point(new_cands[j]), ds.d);
        }

        double next_phi = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+ : next_phi) num_threads(threads) if (threads > 1)
        for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(ds.n); ++i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            const double* x = ds.point(idx);
            double best_d = min_sq_dist[idx];
            std::size_t best_c = nearest_cand[idx];

            for (std::size_t j = 0; j < m_new; ++j) {
                const double dist = sq_dist(x, new_coords.data() + j * ds.d, ds.d);
                if (dist < best_d) {
                    best_d = dist;
                    best_c = base_cand_id + j;
                }
            }
            min_sq_dist[idx] = best_d;
            nearest_cand[idx] = best_c;
            next_phi += best_d;
        }
#else
        {
            std::vector<double> partial(static_cast<std::size_t>(threads), 0.0);
            parallel_for_chunks(ds.n, threads, [&](int tid, std::size_t b, std::size_t e) {
                double lp = 0.0;
                for (std::size_t idx = b; idx < e; ++idx) {
                    const double* x = ds.point(idx);
                    double best_d = min_sq_dist[idx];
                    std::size_t best_c = nearest_cand[idx];
                    for (std::size_t j = 0; j < m_new; ++j) {
                        const double dist = sq_dist(x, new_coords.data() + j * ds.d, ds.d);
                        if (dist < best_d) {
                            best_d = dist;
                            best_c = base_cand_id + j;
                        }
                    }
                    min_sq_dist[idx] = best_d;
                    nearest_cand[idx] = best_c;
                    lp += best_d;
                }
                partial[static_cast<std::size_t>(tid)] = lp;
            });
            for (double v : partial) next_phi += v;
        }
#endif
        phi = next_phi;
        dist_evals += ds.n * m_new;
    }

    // Deduplicate candidate point indices while preserving weights
    // First compute O(n) weights directly from nearest_cand (zero extra distance evaluations!)
    const std::size_t raw_m = cand_indices.size();
    std::vector<double> raw_weights(raw_m, 0.0);
    for (std::size_t i = 0; i < ds.n; ++i) {
        raw_weights[nearest_cand[i]] += 1.0;
    }

    // Ensure we have at least k candidates (fallback if oversampling was tiny)
    if (cand_indices.size() < cfg.k) {
        std::unordered_set<std::size_t> existing(cand_indices.begin(), cand_indices.end());
        while (cand_indices.size() < cfg.k) {
            const std::size_t pick = uni_idx(master_rng);
            if (existing.insert(pick).second) {
                cand_indices.push_back(pick);
                raw_weights.push_back(1.0);
            }
        }
    }

    const std::size_t m = cand_indices.size();
    std::vector<double> cand_coords(m * ds.d);
    for (std::size_t j = 0; j < m; ++j) {
        copy_point(cand_coords.data() + j * ds.d, ds.point(cand_indices[j]), ds.d);
    }

    SeedingResult res;
    if (m == cfg.k) {
        res.centers = std::move(cand_coords);
    } else {
        res.centers = weighted_kmeans_pp(
            cand_coords.data(),
            raw_weights,
            m,
            ds.d,
            cfg.k,
            cfg.seed ^ 0x517cc1b727220a95ULL,
            dist_evals
        );
    }

    res.distance_evals = dist_evals;
    res.num_candidates = m;
    res.seeding_time_ms = elapsed_ms(t0, Clock::now());
    return res;
}

} // namespace km
