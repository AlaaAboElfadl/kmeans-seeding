#pragma once

#include <algorithm>
#include <cstddef>
#include <thread>
#include <vector>

namespace km {

// Portable static-chunked parallel loop fallback when OpenMP is unavailable.
// Calls fn(tid, begin, end) across `threads` static partitions of [0, n).
template <typename Fn>
inline void parallel_for_chunks(std::size_t n, int threads, Fn&& fn) {
    if (threads <= 1 || n < 1024) {
        fn(0, std::size_t{0}, n);
        return;
    }
    const std::size_t T = static_cast<std::size_t>(threads);
    const std::size_t chunk = (n + T - 1) / T;
    std::vector<std::thread> workers;
    workers.reserve(T - 1);
    for (std::size_t t = 1; t < T; ++t) {
        const std::size_t begin = std::min(t * chunk, n);
        const std::size_t end = std::min((t + 1) * chunk, n);
        workers.emplace_back([&, t, begin, end]() {
            if (begin < end) {
                fn(static_cast<int>(t), begin, end);
            }
        });
    }
    fn(0, std::size_t{0}, std::min(chunk, n));
    for (auto& w : workers) {
        w.join();
    }
}

} // namespace km
