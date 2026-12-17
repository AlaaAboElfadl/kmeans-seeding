#include "baseline_mlpack.hpp"
#include "dataset.hpp"
#include "lloyd.hpp"
#include "metrics.hpp"
#include "seeding.hpp"

#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void print_csv_header(std::ostream& os) {
    os << "dataset,algorithm,lloyd_variant,n,d,k,seed,threads,rounds,oversampling,"
       << "seeding_time_ms,lloyd_time_ms,total_time_ms,"
       << "initial_sse,final_sse,iterations,"
       << "seeding_dist_evals,lloyd_dist_evals,total_dist_evals,"
       << "num_candidates,peak_memory_kb\n";
}

void print_csv_row(std::ostream& os, const km::RunResult& r) {
    os << r.dataset << ','
       << r.algorithm << ','
       << r.lloyd_variant << ','
       << r.n << ','
       << r.d << ','
       << r.k << ','
       << r.seed << ','
       << r.threads << ','
       << r.rounds << ','
       << std::fixed << std::setprecision(4) << r.oversampling << ','
       << std::setprecision(6) << r.seeding_time_ms << ','
       << r.lloyd_time_ms << ','
       << r.total_time_ms << ','
       << std::scientific << std::setprecision(10) << r.initial_sse << ','
       << r.final_sse << ','
       << r.iterations << ','
       << r.seeding_dist_evals << ','
       << r.lloyd_dist_evals << ','
       << r.total_dist_evals << ','
       << r.num_candidates << ','
       << r.peak_memory_kb << '\n';
}

void dump_centers_binary(const std::string& path, const std::vector<double>& centers,
                         std::size_t k, std::size_t d) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Cannot open center dump file: " + path);
    }
    const std::uint32_t k32 = static_cast<std::uint32_t>(k);
    const std::uint32_t d32 = static_cast<std::uint32_t>(d);
    out.write(reinterpret_cast<const char*>(&k32), sizeof(k32));
    out.write(reinterpret_cast<const char*>(&d32), sizeof(d32));
    out.write(reinterpret_cast<const char*>(centers.data()),
              static_cast<std::streamsize>(centers.size() * sizeof(double)));
}

void print_usage() {
    std::cerr
        << "Usage: kmeans_bench [options]\n"
        << "  --dataset <path>         Path to binary .bin dataset\n"
        << "  --synthetic <mode>       Generate synthetic dataset (separated|overlapping|imbalanced)\n"
        << "  --n <N> --d <D>          Synthetic dimensions (default n=10000, d=16)\n"
        << "  --true-k <K>             Synthetic true clusters (default same as --k)\n"
        << "  --data-seed <S>          Synthetic data generation seed (default 12345)\n"
        << "  --algo <name>            random|kmeans++|greedy_kmeans++|kmeans_parallel|\n"
        << "                           multi_random|mlpack_kpp_lloyd|mlpack_kpp_elkan|mlpack_random_lloyd\n"
        << "  --lloyd <variant>        standard|elkan (default standard)\n"
        << "  --k <K>                  Number of clusters (default 10)\n"
        << "  --seed <S>               Starting seed (default 42)\n"
        << "  --repeats <R>            Number of seeds to run (default 1)\n"
        << "  --warmup <W>             Number of untimed warmup runs (default 1)\n"
        << "  --threads <T>            Threads for seeding (default 1)\n"
        << "  --lloyd-threads <T>      Threads for Lloyd's (default 1)\n"
        << "  --rounds <R>             k-means|| rounds r (default 5)\n"
        << "  --oversampling <L>       k-means|| oversampling multiplier l/k (default 2.0)\n"
        << "  --max-iter <M>           Max Lloyd iterations (default 300)\n"
        << "  --tol <T>                Convergence tolerance (default 1e-6)\n"
        << "  --budget-ms <B>          Time budget in ms for multi_random (default 100.0)\n"
        << "  --dump-init <path>       Save initial centers of last run to binary file\n"
        << "  --dump-final <path>      Save final centers of last run to binary file\n"
        << "  --no-header              Omit CSV header line\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string dataset_path;
        std::string synth_mode;
        std::size_t synth_n = 10000;
        std::size_t synth_d = 16;
        std::size_t synth_true_k = 0;
        std::uint64_t data_seed = 12345;

        std::string algo = "kmeans++";
        std::string lloyd_variant = "standard";
        std::size_t k = 10;
        std::uint64_t seed_start = 42;
        std::size_t repeats = 1;
        std::size_t warmup = 1;
        int threads = 1;
        int lloyd_threads = 1;
        int rounds = 5;
        double oversampling = 2.0;
        std::size_t max_iter = 300;
        double tol = 1e-6;
        double budget_ms = 100.0;
        std::string dump_init_path;
        std::string dump_final_path;
        bool print_header = true;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto next_val = [&](const std::string& flag) -> std::string {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("Missing value for " + flag);
                }
                return argv[++i];
            };

            if (arg == "--dataset") dataset_path = next_val(arg);
            else if (arg == "--synthetic") synth_mode = next_val(arg);
            else if (arg == "--n") synth_n = std::stoull(next_val(arg));
            else if (arg == "--d") synth_d = std::stoull(next_val(arg));
            else if (arg == "--true-k") synth_true_k = std::stoull(next_val(arg));
            else if (arg == "--data-seed") data_seed = std::stoull(next_val(arg));
            else if (arg == "--algo") algo = next_val(arg);
            else if (arg == "--lloyd") lloyd_variant = next_val(arg);
            else if (arg == "--k") k = std::stoull(next_val(arg));
            else if (arg == "--seed") seed_start = std::stoull(next_val(arg));
            else if (arg == "--repeats") repeats = std::stoull(next_val(arg));
            else if (arg == "--warmup") warmup = std::stoull(next_val(arg));
            else if (arg == "--threads") threads = std::stoi(next_val(arg));
            else if (arg == "--lloyd-threads") lloyd_threads = std::stoi(next_val(arg));
            else if (arg == "--rounds") rounds = std::stoi(next_val(arg));
            else if (arg == "--oversampling") oversampling = std::stod(next_val(arg));
            else if (arg == "--max-iter") max_iter = std::stoull(next_val(arg));
            else if (arg == "--tol") tol = std::stod(next_val(arg));
            else if (arg == "--budget-ms") budget_ms = std::stod(next_val(arg));
            else if (arg == "--dump-init") dump_init_path = next_val(arg);
            else if (arg == "--dump-final") dump_final_path = next_val(arg);
            else if (arg == "--no-header") print_header = false;
            else if (arg == "--help" || arg == "-h") {
                print_usage();
                return 0;
            } else {
                throw std::invalid_argument("Unknown argument: " + arg);
            }
        }

        // Load or generate dataset BEFORE any timing
        km::Dataset ds;
        if (!dataset_path.empty()) {
            ds = km::load_binary_dataset(dataset_path);
        } else if (!synth_mode.empty()) {
            const std::size_t tk = (synth_true_k > 0) ? synth_true_k : k;
            ds = km::generate_synthetic_gaussian(synth_n, synth_d, tk, synth_mode, data_seed);
        } else {
            throw std::invalid_argument("Must specify either --dataset or --synthetic.");
        }

        km::LloydConfig lcfg;
        lcfg.max_iter = max_iter;
        lcfg.tol = tol;
        lcfg.threads = lloyd_threads;

        auto execute_once = [&](std::uint64_t run_seed,
                                std::vector<double>* out_init = nullptr,
                                std::vector<double>* out_final = nullptr) -> km::RunResult {
            if (algo.rfind("mlpack_", 0) == 0) {
                return km::run_mlpack_baseline(ds, k, run_seed, max_iter, algo);
            }
            if (algo == "multi_random") {
                return km::run_multi_random_budget(ds, k, run_seed, budget_ms, lloyd_variant, lcfg);
            }

            km::SeedingConfig scfg;
            scfg.k = k;
            scfg.seed = run_seed;
            scfg.threads = threads;
            scfg.rounds = rounds;
            scfg.oversampling_factor = oversampling;

            km::SeedingResult sres;
            if (algo == "random") {
                sres = km::seed_random(ds, scfg);
            } else if (algo == "kmeans++") {
                sres = km::seed_kmeans_pp(ds, scfg);
            } else if (algo == "greedy_kmeans++") {
                sres = km::seed_greedy_kmeans_pp(ds, scfg);
            } else if (algo == "kmeans_parallel") {
                sres = km::seed_kmeans_parallel(ds, scfg);
            } else {
                throw std::invalid_argument("Unknown algorithm: " + algo);
            }

            km::LloydResult lres = (lloyd_variant == "elkan")
                ? km::run_lloyd_elkan(ds, sres.centers, k, lcfg)
                : km::run_lloyd_standard(ds, sres.centers, k, lcfg);

            if (out_init) *out_init = sres.centers;
            if (out_final) *out_final = lres.centers;

            km::RunResult r;
            r.dataset = ds.name;
            r.algorithm = algo;
            r.lloyd_variant = lloyd_variant;
            r.n = ds.n;
            r.d = ds.d;
            r.k = k;
            r.seed = run_seed;
            r.threads = threads;
            r.rounds = (algo == "kmeans_parallel") ? rounds : 0;
            r.oversampling = (algo == "kmeans_parallel") ? oversampling : 0.0;
            r.seeding_time_ms = sres.seeding_time_ms;
            r.lloyd_time_ms = lres.lloyd_time_ms;
            r.total_time_ms = sres.seeding_time_ms + lres.lloyd_time_ms;
            r.initial_sse = lres.initial_sse;
            r.final_sse = lres.final_sse;
            r.iterations = lres.iterations;
            r.seeding_dist_evals = sres.distance_evals;
            r.lloyd_dist_evals = lres.distance_evals;
            r.total_dist_evals = sres.distance_evals + lres.distance_evals;
            r.num_candidates = sres.num_candidates;
            r.peak_memory_kb = km::get_peak_memory_kb();
            return r;
        };

        // Untimed warm-up runs
        for (std::size_t w = 0; w < warmup; ++w) {
            volatile double sink = execute_once(seed_start + 99991ULL + w).final_sse;
            (void)sink;
        }

        if (print_header) {
            print_csv_header(std::cout);
        }

        std::vector<double> last_init;
        std::vector<double> last_final;

        for (std::size_t r = 0; r < repeats; ++r) {
            const std::uint64_t run_seed = seed_start + r;
            const bool capture = (r + 1 == repeats) &&
                                 (!dump_init_path.empty() || !dump_final_path.empty());
            const km::RunResult res = execute_once(
                run_seed,
                capture ? &last_init : nullptr,
                capture ? &last_final : nullptr
            );
            print_csv_row(std::cout, res);
        }

        if (!dump_init_path.empty() && !last_init.empty()) {
            dump_centers_binary(dump_init_path, last_init, k, ds.d);
        }
        if (!dump_final_path.empty() && !last_final.empty()) {
            dump_centers_binary(dump_final_path, last_final, k, ds.d);
        }

        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << '\n';
        return 1;
    }
}
