#include "lloyd.hpp"
#include "parallel.hpp"
#include "seeding.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace km {

namespace {

using Clock = std::chrono::steady_clock;

inline double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

} // namespace

// -----------------------------------------------------------------------------
// Standard Lloyd's Algorithm
// -----------------------------------------------------------------------------
LloydResult run_lloyd_standard(
    const Dataset& ds,
    const std::vector<double>& init_centers,
    std::size_t k,
    const LloydConfig& cfg
) {
    if (k == 0 || k > ds.n || init_centers.size() != k * ds.d) {
        throw std::invalid_argument("Invalid arguments to run_lloyd_standard.");
    }

    const auto t0 = Clock::now();
    const std::size_t n = ds.n;
    const std::size_t d = ds.d;
    const int threads = std::max(1, cfg.threads);

    LloydResult res;
    res.centers = init_centers;
    res.labels.assign(n, std::numeric_limits<std::size_t>::max());

    std::vector<double> new_centers(k * d);
    std::vector<std::size_t> counts(k);
    std::vector<double> point_sq_dist(n, 0.0);

    std::uint64_t dist_evals = 0;
    double last_sse = 0.0;

    for (std::size_t iter = 0; iter < cfg.max_iter; ++iter) {
        std::size_t changed = 0;
        double sse = 0.0;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+ : changed, sse) num_threads(threads) if (threads > 1)
        for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n); ++i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            const double* x = ds.point(idx);
            double best_dist = std::numeric_limits<double>::infinity();
            std::size_t best_c = 0;

            for (std::size_t c = 0; c < k; ++c) {
                const double dist = sq_dist(x, res.centers.data() + c * d, d);
                if (dist < best_dist) {
                    best_dist = dist;
                    best_c = c;
                }
            }
            if (res.labels[idx] != best_c) {
                res.labels[idx] = best_c;
                changed += 1;
            }
            point_sq_dist[idx] = best_dist;
            sse += best_dist;
        }
#else
        {
            std::vector<std::size_t> p_chg(static_cast<std::size_t>(threads), 0);
            std::vector<double> p_sse(static_cast<std::size_t>(threads), 0.0);
            parallel_for_chunks(n, threads, [&](int tid, std::size_t b, std::size_t e) {
                std::size_t lchg = 0;
                double lsse = 0.0;
                for (std::size_t idx = b; idx < e; ++idx) {
                    const double* x = ds.point(idx);
                    double best_dist = std::numeric_limits<double>::infinity();
                    std::size_t best_c = 0;
                    for (std::size_t c = 0; c < k; ++c) {
                        const double dist = sq_dist(x, res.centers.data() + c * d, d);
                        if (dist < best_dist) {
                            best_dist = dist;
                            best_c = c;
                        }
                    }
                    if (res.labels[idx] != best_c) {
                        res.labels[idx] = best_c;
                        lchg += 1;
                    }
                    point_sq_dist[idx] = best_dist;
                    lsse += best_dist;
                }
                p_chg[static_cast<std::size_t>(tid)] = lchg;
                p_sse[static_cast<std::size_t>(tid)] = lsse;
            });
            for (std::size_t v : p_chg) changed += v;
            for (double v : p_sse) sse += v;
        }
#endif
        dist_evals += n * k;

        if (iter == 0) {
            res.initial_sse = sse;
        }
        last_sse = sse;
        res.iterations = iter + 1;

        if (changed == 0 && iter > 0) {
            break;
        }

        // Accumulate new centroids
        std::fill(new_centers.begin(), new_centers.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);

        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t c = res.labels[i];
            counts[c] += 1;
            const double* x = ds.point(i);
            double* dst = new_centers.data() + c * d;
            for (std::size_t j = 0; j < d; ++j) {
                dst[j] += x[j];
            }
        }

        // Handle empty clusters deterministically by relocating to farthest assigned point
        for (std::size_t c = 0; c < k; ++c) {
            if (counts[c] == 0) {
                std::size_t farthest_idx = 0;
                double max_d = -1.0;
                for (std::size_t i = 0; i < n; ++i) {
                    if (point_sq_dist[i] > max_d) {
                        max_d = point_sq_dist[i];
                        farthest_idx = i;
                    }
                }
                std::memcpy(new_centers.data() + c * d, ds.point(farthest_idx), d * sizeof(double));
                point_sq_dist[farthest_idx] = -1.0; // Avoid picking same point twice
            } else {
                const double inv = 1.0 / static_cast<double>(counts[c]);
                double* dst = new_centers.data() + c * d;
                for (std::size_t j = 0; j < d; ++j) {
                    dst[j] *= inv;
                }
            }
        }

        // Compute Frobenius norm of center shift for stopping criterion
        double shift_sq = 0.0;
        double center_sq = 0.0;
        for (std::size_t idx = 0; idx < k * d; ++idx) {
            const double diff = new_centers[idx] - res.centers[idx];
            shift_sq += diff * diff;
            center_sq += new_centers[idx] * new_centers[idx];
        }

        res.centers.swap(new_centers);

        if (cfg.tol > 0.0 && shift_sq <= cfg.tol * cfg.tol * std::max(1.0, center_sq)) {
            // Recompute exact SSE for final updated centers
            last_sse = compute_sse(ds, res.centers, k);
            dist_evals += n * k;
            break;
        }
    }

    // Ensure final_sse matches final centers
    res.final_sse = last_sse;
    res.distance_evals = dist_evals;
    res.lloyd_time_ms = elapsed_ms(t0, Clock::now());
    return res;
}

// -----------------------------------------------------------------------------
// Elkan's Triangle-Inequality Accelerated Lloyd's Algorithm (Elkan, 2003)
// Exact same clustering as Standard Lloyd's with far fewer distance evaluations.
// -----------------------------------------------------------------------------
LloydResult run_lloyd_elkan(
    const Dataset& ds,
    const std::vector<double>& init_centers,
    std::size_t k,
    const LloydConfig& cfg
) {
    if (k == 0 || k > ds.n || init_centers.size() != k * ds.d) {
        throw std::invalid_argument("Invalid arguments to run_lloyd_elkan.");
    }

    const auto t0 = Clock::now();
    const std::size_t n = ds.n;
    const std::size_t d = ds.d;

    LloydResult res;
    res.centers = init_centers;
    res.labels.assign(n, 0);

    std::vector<double> lower(n * k, 0.0);
    std::vector<double> upper(n, 0.0);
    std::vector<double> c_dist(k * k, 0.0);
    std::vector<double> half_min_c_dist(k, 0.0);
    std::vector<double> new_centers(k * d, 0.0);
    std::vector<double> shift(k, 0.0);
    std::vector<std::size_t> counts(k, 0);

    std::uint64_t dist_evals = 0;

    auto update_center_distances = [&]() {
        for (std::size_t c1 = 0; c1 < k; ++c1) {
            c_dist[c1 * k + c1] = 0.0;
            double min_d = std::numeric_limits<double>::infinity();
            for (std::size_t c2 = 0; c2 < k; ++c2) {
                if (c2 == c1) continue;
                double dist_val;
                if (c2 < c1) {
                    dist_val = c_dist[c2 * k + c1];
                } else {
                    dist_val = std::sqrt(sq_dist(res.centers.data() + c1 * d,
                                                 res.centers.data() + c2 * d, d));
                    c_dist[c1 * k + c2] = dist_val;
                    c_dist[c2 * k + c1] = dist_val;
                    dist_evals += 1;
                }
                if (dist_val < min_d) min_d = dist_val;
            }
            half_min_c_dist[c1] = (k > 1) ? (0.5 * min_d) : std::numeric_limits<double>::infinity();
        }
    };

    // Initial assignment using triangle inequality
    update_center_distances();
    double init_sse = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double* x = ds.point(i);
        std::size_t best_c = 0;
        double best_d = std::sqrt(sq_dist(x, res.centers.data(), d));
        dist_evals += 1;
        lower[i * k + 0] = best_d;

        for (std::size_t c = 1; c < k; ++c) {
            if (c_dist[best_c * k + c] < 2.0 * best_d) {
                const double dist = std::sqrt(sq_dist(x, res.centers.data() + c * d, d));
                dist_evals += 1;
                lower[i * k + c] = dist;
                if (dist < best_d) {
                    best_d = dist;
                    best_c = c;
                }
            }
        }
        res.labels[i] = best_c;
        upper[i] = best_d;
        init_sse += best_d * best_d;
    }
    res.initial_sse = init_sse;

    // Main Elkan loop
    for (std::size_t iter = 0; iter < cfg.max_iter; ++iter) {
        res.iterations = iter + 1;

        if (iter > 0) {
            update_center_distances();
            std::size_t changed = 0;

            for (std::size_t i = 0; i < n; ++i) {
                std::size_t a = res.labels[i];
                double u = upper[i];
                if (u <= half_min_c_dist[a]) {
                    continue;
                }

                const double* x = ds.point(i);
                bool r = true; // upper bound may be out-of-date
                double* low_i = lower.data() + i * k;

                for (std::size_t c = 0; c < k; ++c) {
                    if (c == a) continue;
                    const double half_cd = 0.5 * c_dist[a * k + c];
                    if (u > low_i[c] && u > half_cd) {
                        if (r) {
                            u = std::sqrt(sq_dist(x, res.centers.data() + a * d, d));
                            dist_evals += 1;
                            low_i[a] = u;
                            r = false;
                        }
                        if (u > low_i[c] && u > half_cd) {
                            const double dist = std::sqrt(sq_dist(x, res.centers.data() + c * d, d));
                            dist_evals += 1;
                            low_i[c] = dist;
                            if (dist < u) {
                                a = c;
                                u = dist;
                                changed += 1;
                            }
                        }
                    }
                }
                res.labels[i] = a;
                upper[i] = u;
            }

            if (changed == 0) {
                break;
            }
        }

        // Accumulate new centroids
        std::fill(new_centers.begin(), new_centers.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);

        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t c = res.labels[i];
            counts[c] += 1;
            const double* x = ds.point(i);
            double* dst = new_centers.data() + c * d;
            for (std::size_t j = 0; j < d; ++j) {
                dst[j] += x[j];
            }
        }

        // Handle empty clusters
        for (std::size_t c = 0; c < k; ++c) {
            if (counts[c] == 0) {
                std::size_t farthest_idx = 0;
                double max_u = -1.0;
                for (std::size_t i = 0; i < n; ++i) {
                    if (upper[i] > max_u) {
                        max_u = upper[i];
                        farthest_idx = i;
                    }
                }
                std::memcpy(new_centers.data() + c * d, ds.point(farthest_idx), d * sizeof(double));
                upper[farthest_idx] = -1.0;
            } else {
                const double inv = 1.0 / static_cast<double>(counts[c]);
                double* dst = new_centers.data() + c * d;
                for (std::size_t j = 0; j < d; ++j) {
                    dst[j] *= inv;
                }
            }
        }

        // Compute per-center shifts & total shift
        double shift_sq = 0.0;
        double center_sq = 0.0;
        for (std::size_t c = 0; c < k; ++c) {
            const double s2 = sq_dist(res.centers.data() + c * d, new_centers.data() + c * d, d);
            shift[c] = std::sqrt(s2);
            shift_sq += s2;
            for (std::size_t j = 0; j < d; ++j) {
                const double v = new_centers[c * d + j];
                center_sq += v * v;
            }
        }

        res.centers.swap(new_centers);

        if (cfg.tol > 0.0 && shift_sq <= cfg.tol * cfg.tol * std::max(1.0, center_sq)) {
            break;
        }

        // Update lower and upper bounds
        for (std::size_t i = 0; i < n; ++i) {
            double* low_i = lower.data() + i * k;
            for (std::size_t c = 0; c < k; ++c) {
                const double v = low_i[c] - shift[c];
                low_i[c] = (v > 0.0) ? v : 0.0;
            }
            upper[i] = std::max(0.0, upper[i]) + shift[res.labels[i]];
        }
    }

    // Exact final SSE using final assignments & centers (O(n*d) only)
    double exact_sse = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double* x = ds.point(i);
        // Verify exact nearest center for final SSE accuracy
        double best = std::numeric_limits<double>::infinity();
        for (std::size_t c = 0; c < k; ++c) {
            const double dist = sq_dist(x, res.centers.data() + c * d, d);
            if (dist < best) best = dist;
        }
        exact_sse += best;
    }

    res.final_sse = exact_sse;
    res.distance_evals = dist_evals;
    res.lloyd_time_ms = elapsed_ms(t0, Clock::now());
    return res;
}

// -----------------------------------------------------------------------------
// Equal-Time-Budget Multi-Start Random Baseline
// -----------------------------------------------------------------------------
RunResult run_multi_random_budget(
    const Dataset& ds,
    std::size_t k,
    std::uint64_t base_seed,
    double time_budget_ms,
    const std::string& lloyd_variant,
    const LloydConfig& lloyd_cfg
) {
    const auto t_start = Clock::now();

    RunResult best_res;
    best_res.dataset = ds.name;
    best_res.algorithm = "multi_random";
    best_res.lloyd_variant = lloyd_variant;
    best_res.n = ds.n;
    best_res.d = ds.d;
    best_res.k = k;
    best_res.seed = base_seed;
    best_res.threads = lloyd_cfg.threads;
    best_res.final_sse = std::numeric_limits<double>::infinity();

    std::size_t restarts = 0;
    double total_seeding_ms = 0.0;
    double total_lloyd_ms = 0.0;
    std::size_t total_iters = 0;
    std::uint64_t total_seed_evals = 0;
    std::uint64_t total_lloyd_evals = 0;

    while (true) {
        SeedingConfig scfg;
        scfg.k = k;
        scfg.seed = base_seed + restarts * 1000003ULL;
        scfg.threads = lloyd_cfg.threads;

        const SeedingResult sres = seed_random(ds, scfg);
        const LloydResult lres = (lloyd_variant == "elkan")
            ? run_lloyd_elkan(ds, sres.centers, k, lloyd_cfg)
            : run_lloyd_standard(ds, sres.centers, k, lloyd_cfg);

        restarts += 1;
        total_seeding_ms += sres.seeding_time_ms;
        total_lloyd_ms += lres.lloyd_time_ms;
        total_iters += lres.iterations;
        total_seed_evals += sres.distance_evals;
        total_lloyd_evals += lres.distance_evals;

        if (lres.final_sse < best_res.final_sse) {
            best_res.final_sse = lres.final_sse;
            best_res.initial_sse = lres.initial_sse;
        }

        const double spent = elapsed_ms(t_start, Clock::now());
        if (spent >= time_budget_ms) {
            break;
        }
    }

    best_res.seeding_time_ms = total_seeding_ms;
    best_res.lloyd_time_ms = total_lloyd_ms;
    best_res.total_time_ms = elapsed_ms(t_start, Clock::now());
    best_res.iterations = total_iters;
    best_res.seeding_dist_evals = total_seed_evals;
    best_res.lloyd_dist_evals = total_lloyd_evals;
    best_res.total_dist_evals = total_seed_evals + total_lloyd_evals;
    best_res.num_candidates = restarts; // Store number of restarts achieved in budget
    best_res.peak_memory_kb = get_peak_memory_kb();
    return best_res;
}

} // namespace km
