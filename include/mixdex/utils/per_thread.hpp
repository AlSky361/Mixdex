/// @file per_thread.hpp
/// @brief Provides storage indexed by worker thread.

#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>

#include "mixdex/utils/aliases.hpp"
#include "mixdex/utils/constants.hpp"
#include "mixdex/utils/omp_macros.hpp"

namespace mixdex {

/// @brief Stores an aligned slot for each worker thread.
/// Read and combine worker results after the parallel region.
template <class T>
class PerThread {
public:
    /// @param threads Slot count, clamped to at least one.
    explicit PerThread(int threads) : slots_(static_cast<std::size_t>(std::max(threads, 1))) {
    }

    /// @return Allocated slot count, which may exceed the active worker count.
    int threads() const noexcept {
        return static_cast<int>(slots_.size());
    }

    /// @pre The current worker index is smaller than the slot count.
    /// @return The current worker's slot, or slot zero without OpenMP.
    T& local() noexcept {
        return slots_[static_cast<std::size_t>(MIXDEX_OMP_THREAD_NUM())].value;
    }

    /// @param t Slot index in [0, threads()).
    /// @return The borrowed value for that slot.
    const T& slot(int t) const noexcept {
        return slots_[static_cast<std::size_t>(t)].value;
    }

private:
    struct alignas(constants::kCacheLineBytes) Slot {
        T value{};
    };

    std::vector<Slot> slots_;
};

}  // namespace mixdex
