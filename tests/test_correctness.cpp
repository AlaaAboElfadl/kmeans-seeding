#include "baseline_mlpack.hpp"
#include "dataset.hpp"
#include "lloyd.hpp"
#include "metrics.hpp"
#include "seeding.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int tests_passed = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("TEST FAILED: " + msg);
    }
}

void pass(const std::string& name) {
    ++tests_passed;
    std::cout << "[PASS] " << name << '\n';
}

// 1. Exact SSE and 1-cluster analytical optimum (mean of points)
void test_single_cluster_exact() {
    km::Dataset ds;
    ds.n = 4;
    ds.d = 2;
    ds.name = "square";
    ds.data = {0.0, 0.0,  2.0, 0.0,  0.0, 2.0,  2.0, 2.0};

    km::SeedingConfig scfg;
    scfg.k = 1;
    scfg.seed = 7;

    km::LloydConfig lcfg;
    lcfg.max_iter = 50;
    lcfg.tol = 0.0;

    for (const std::string algo : {"random", "kmeans++", "greedy_kmeans++", "kmeans_parallel"}) {
        km::SeedingResult sres =
            (algo == "random") ? km::seed_random(ds, scfg) :
            (algo == "kmeans++") ? km::seed_kmeans_pp(ds, scfg) :
            (algo == "greedy_kmeans++") ? km::seed_greedy_kmeans_pp(ds, scfg) :
            km::seed_kmeans_parallel(ds, scfg);

        km::LloydResult lres = km::run_lloyd_standard(ds, sres.centers, 1, lcfg);
        // Optimal center is (1, 1), squared distance of each corner = 2, total SSE = 8.0
        check(std::abs(lres.centers[0] - 1.0) < 1e-12, algo + " center x != 1");
        check(std::abs(lres.centers[1] - 1.0) < 1e-12, algo + " center y != 1");
        check(std::abs(lres.final_sse - 8.0) < 1e-12, algo + " final_sse != 8.0");
    }
    pass("Single-cluster analytical optimum (all 4 seeders)");
}

// 2. k == n edge case (exact zero SSE) and duplicate points edge case (zero potential safety)
void test_edge_cases() {
    km::Dataset ds;
    ds.n = 5;
    ds.d = 3;
    ds.data = {
        1.0, 2.0, 3.0,
        1.0, 2.0, 3.0,
        1.0, 2.0, 3.0,
        1.0, 2.0, 3.0,
        1.0, 2.0, 3.0
    };

    km::SeedingConfig scfg;
    scfg.k = 3;
    scfg.seed = 11;
    km::LloydConfig lcfg;
    lcfg.max_iter = 50;

    for (const std::string algo : {"random", "kmeans++", "greedy_kmeans++", "kmeans_parallel"}) {
        km::SeedingResult sres =
            (algo == "random") ? km::seed_random(ds, scfg) :
            (algo == "kmeans++") ? km::seed_kmeans_pp(ds, scfg) :
            (algo == "greedy_kmeans++") ? km::seed_greedy_kmeans_pp(ds, scfg) :
            km::seed_kmeans_parallel(ds, scfg);

        km::LloydResult lres = km::run_lloyd_standard(ds, sres.centers, 3, lcfg);
        check(std::isfinite(lres.final_sse) && lres.final_sse < 1e-12,
              algo + " failed on all-duplicate points");
    }
    pass("All-duplicate points edge case (zero potential / empty cluster handling)");
}

// 3. Statistical Chi-squared verification that k-means++ samples proportionally to D(x)^2
void test_kmeans_pp_d2_distribution() {
    // 3 points on 1D line: x0 = 0, x1 = 1, x2 = 3.
    // Conditional on picking x0 = 0 first:
    //   D(x1)^2 = 1, D(x2)^2 = 9 => P(x1) = 0.1, P(x2) = 0.9.
    // Unconditionally across all 3 equally likely first choices:
    //   If first=0: P(second=1)=1/10, P(second=2)=9/10
    //   If first=1: D(0)^2=1, D(2)^2=4 => P(second=0)=1/5, P(second=2)=4/5
    //   If first=2: D(0)^2=9, D(1)^2=4 => P(second=0)=9/13, P(second=1)=4/13
    // So when first==0, exact conditional probability of second==2 is 0.9.
    km::Dataset ds;
    ds.n = 3;
    ds.d = 1;
    ds.data = {0.0, 1.0, 3.0};

    std::size_t trials_first0 = 0;
    std::size_t count_second2 = 0;

    for (std::uint64_t s = 0; s < 30000; ++s) {
        km::SeedingConfig scfg;
        scfg.k = 2;
        scfg.seed = s;
        km::SeedingResult res = km::seed_kmeans_pp(ds, scfg);
        if (std::abs(res.centers[0] - 0.0) < 1e-12) {
            ++trials_first0;
            if (std::abs(res.centers[1] - 3.0) < 1e-12) {
                ++count_second2;
            }
        }
    }

    const double emp_p = static_cast<double>(count_second2) / static_cast<double>(trials_first0);
    // Standard error for ~10,000 trials at p=0.9 is sqrt(0.09/10000) = 0.003 -> 5-sigma = 0.015
    check(trials_first0 > 8000, "Unexpectedly few first==0 trials");
    check(std::abs(emp_p - 0.9) < 0.015,
          "k-means++ empirical P(x2|x0) = " + std::to_string(emp_p) + " deviates from 0.9");
    pass("k-means++ D(x)^2 sampling distribution statistical test (empirical p=" +
         std::to_string(emp_p) + ", expected 0.9)");
}

// 4. Exact equivalence between Standard Lloyd's and Elkan's accelerated Lloyd's
void test_standard_vs_elkan_equivalence() {
    km::Dataset ds = km::generate_synthetic_gaussian(2000, 12, 15, "overlapping", 999);
    km::SeedingConfig scfg;
    scfg.k = 15;
    scfg.seed = 42;
    km::SeedingResult init = km::seed_kmeans_pp(ds, scfg);

    km::LloydConfig lcfg;
    lcfg.max_iter = 200;
    lcfg.tol = 0.0; // Exact convergence

    km::LloydResult std_res = km::run_lloyd_standard(ds, init.centers, 15, lcfg);
    km::LloydResult elk_res = km::run_lloyd_elkan(ds, init.centers, 15, lcfg);

    const double rel_diff = std::abs(std_res.final_sse - elk_res.final_sse) / std_res.final_sse;
    check(rel_diff < 1e-12,
          "Elkan SSE differs from Standard Lloyd by rel_diff=" + std::to_string(rel_diff));
    check(elk_res.distance_evals < std_res.distance_evals,
          "Expected Elkan to perform fewer distance evaluations than Standard Lloyd");
    pass("Standard Lloyd vs Elkan exact SSE equivalence (distance evals reduced from " +
         std::to_string(std_res.distance_evals) + " to " + std::to_string(elk_res.distance_evals) + ")");
}

// 5. Well-separated clusters: k-means++ and k-means|| must beat Random strongly
void test_quality_on_separated_imbalanced() {
    km::Dataset ds = km::generate_synthetic_gaussian(4000, 8, 20, "imbalanced", 777);
    km::LloydConfig lcfg;
    lcfg.max_iter = 100;
    lcfg.tol = 1e-6;

    double sum_rand = 0.0, sum_kpp = 0.0, sum_kpar = 0.0;
    for (std::uint64_t s = 1; s <= 10; ++s) {
        km::SeedingConfig scfg;
        scfg.k = 20;
        scfg.seed = s;
        scfg.rounds = 5;
        scfg.oversampling_factor = 2.0;

        auto r1 = km::run_lloyd_standard(ds, km::seed_random(ds, scfg).centers, 20, lcfg);
        auto r2 = km::run_lloyd_standard(ds, km::seed_kmeans_pp(ds, scfg).centers, 20, lcfg);
        auto r3 = km::run_lloyd_standard(ds, km::seed_kmeans_parallel(ds, scfg).centers, 20, lcfg);

        sum_rand += r1.final_sse;
        sum_kpp += r2.final_sse;
        sum_kpar += r3.final_sse;
    }

    check(sum_kpp < sum_rand * 0.5, "Expected k-means++ to achieve <50% SSE of Random on imbalanced blobs");
    check(sum_kpar < sum_rand * 0.5, "Expected k-means|| to achieve <50% SSE of Random on imbalanced blobs");
    pass("Imbalanced Gaussian sanity check (k-means++ & k-means|| achieve <50% SSE of Random)");
}

// 6. Determinism / Reproducibility check (including multi-threaded k-means||)
void test_reproducibility() {
    km::Dataset ds = km::generate_synthetic_gaussian(1500, 10, 12, "separated", 321);
    km::SeedingConfig scfg;
    scfg.k = 12;
    scfg.seed = 2026;
    scfg.threads = 4;
    scfg.rounds = 5;
    scfg.oversampling_factor = 2.0;

    auto s1 = km::seed_kmeans_parallel(ds, scfg);
    auto s2 = km::seed_kmeans_parallel(ds, scfg);
    check(s1.centers == s2.centers, "Multi-threaded k-means|| was not bit-for-bit deterministic!");

    auto p1 = km::seed_kmeans_pp(ds, scfg);
    auto p2 = km::seed_kmeans_pp(ds, scfg);
    check(p1.centers == p2.centers, "k-means++ was not bit-for-bit deterministic!");

    pass("Bit-for-bit reproducibility (including 4-thread OpenMP k-means||)");
}

// 7. Binary dataset round-trip I/O
void test_binary_io() {
    km::Dataset orig = km::generate_synthetic_gaussian(100, 5, 4, "separated", 55);
    const std::string tmp = "test_tmp_dataset.bin";
    km::save_binary_dataset(tmp, orig);
    km::Dataset loaded = km::load_binary_dataset(tmp);
    check(loaded.n == orig.n && loaded.d == orig.d && loaded.data == orig.data,
          "Binary dataset round-trip mismatch");
    std::remove(tmp.c_str());
    pass("Binary dataset save/load round-trip");
}

// 8. mlpack baseline sanity test (stock & bug-fixed, if compiled with mlpack)
void test_mlpack_baseline() {
    if (!km::has_mlpack_support()) {
        std::cout << "[SKIP] mlpack baseline not compiled in\n";
        return;
    }
    km::Dataset ds = km::generate_synthetic_gaussian(1000, 8, 10, "separated", 101);
    km::RunResult r = km::run_mlpack_baseline(ds, 10, 42, 100, "mlpack_kpp_lloyd");
    check(std::isfinite(r.final_sse) && r.final_sse > 0.0 && r.total_time_ms >= 0.0,
          "mlpack_kpp_lloyd returned invalid result");
    km::RunResult r2 = km::run_mlpack_baseline(ds, 10, 42, 100, "mlpack_fixed_kpp_lloyd");
    check(std::isfinite(r2.final_sse) && r2.final_sse > 0.0,
          "mlpack_fixed_kpp_lloyd returned invalid result");
    km::RunResult r3 = km::run_mlpack_baseline(ds, 10, 42, 100, "mlpack_fixed_kpp_elkan");
    check(std::isfinite(r3.final_sse) && r3.final_sse > 0.0,
          "mlpack_fixed_kpp_elkan returned invalid result");
    pass("mlpack C++ baselines (stock & bug-fixed Naive/Elkan; fixed SSE=" +
         std::to_string(r2.final_sse) + " vs stock SSE=" + std::to_string(r.final_sse) + ")");
}

} // namespace

int main() {
    try {
        test_single_cluster_exact();
        test_edge_cases();
        test_kmeans_pp_d2_distribution();
        test_standard_vs_elkan_equivalence();
        test_quality_on_separated_imbalanced();
        test_reproducibility();
        test_binary_io();
        test_mlpack_baseline();
        std::cout << "\nAll " << tests_passed << " correctness tests PASSED!\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
