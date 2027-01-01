/// @file parallel.hpp
/// @brief Provides parallel loops and exception propagation.

#pragma once
#include <atomic>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "mixdex/utils/aliases.hpp"
#include "mixdex/utils/exceptions.hpp"
#include "mixdex/utils/omp_macros.hpp"

namespace mixdex {

/// @brief Selects how parallel loop work is assigned.
enum class Schedule {
    Static,
    Dynamic,
    Guided
};

namespace detail {

/// @brief Transfers the lowest-index worker exception out of a parallel loop.
class ExceptionSink {
public:
    /// @param index Logical iteration index, independent of scheduling.
    /// @param f Callback skipped if a lower index has already failed.
    template <class F>
    void run(std::uintmax_t index, F&& f) noexcept {
        if (index >= limit_.load(std::memory_order_relaxed))
        {
            return;
        }
        try
        { f(); } catch (...)
        { capture(index); }
    }

    /// @brief Rethrows the saved exception after all workers have joined.
    void rethrow_if_failed() {
        if (first_)
        {
            std::rethrow_exception(first_);
        }
    }

private:
    void capture(std::uintmax_t index) noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        if (index < limit_.load(std::memory_order_relaxed))
        {
            first_ = std::current_exception();
            limit_.store(index, std::memory_order_relaxed);
        }
    }

    std::mutex mutex_;  // Serializes exception capture.
    std::exception_ptr first_;
    std::atomic<std::uintmax_t> limit_{std::numeric_limits<std::uintmax_t>::max()};
};

/// @brief Selects a work schedule at compile time.
template <Schedule S>
using ScheduleTag = std::integral_constant<Schedule, S>;

/// @brief Runs fixed chunks.
/// @param count Iteration count.
/// @param run Iteration callback.
template <typename I, typename F>
void parallel_loop(I count, F&& run, ScheduleTag<Schedule::Static>) {
    MIXDEX_OMP_STATIC
    for (I i = 0; i < count; ++i)
    {
        run(i);
    }
}

/// @brief Runs progressively smaller chunks.
/// @param count Iteration count.
/// @param run Iteration callback.
template <typename I, typename F>
void parallel_loop(I count, F&& run, ScheduleTag<Schedule::Guided>) {
    MIXDEX_OMP_GUIDED
    for (I i = 0; i < count; ++i)
    {
        run(i);
    }
}

/// @brief Assigns chunks to available workers.
/// @param count Iteration count.
/// @param run Iteration callback.
template <typename I, typename F, Schedule S>
void parallel_loop(I count, F&& run, ScheduleTag<S>) {
    MIXDEX_OMP_DYNAMIC
    for (I i = 0; i < count; ++i)
    {
        run(i);
    }
}

}  // namespace detail

/// @brief Runs a callback for indices in [0, n), with OpenMP when enabled.
/// @param n Nonnegative count representable by the signed callback index type.
/// @param f Callback accepting a signed index; calls may run concurrently.
/// @throws std::invalid_argument If n is negative.
/// @throws std::length_error If n exceeds the callback index range.
/// The lowest failing iteration supplies the exception after all workers join.
template <Schedule S = Schedule::Dynamic, class N, class F>
void parallel_for(N n, F&& f) {
    static_assert(std::is_integral_v<N> && !std::is_same_v<N, bool>,
                  "parallel_for requires an integer count other than bool");
    using I = std::common_type_t<int, std::make_signed_t<N>>;  // Widen small counters.
    if (std::cmp_less(+n, 0))
    {
        mixdex::detail::fail<std::invalid_argument>("parallel_for count must be nonnegative");
    }
    if (!std::in_range<I>(+n))
    {
        mixdex::detail::fail<std::length_error>(
            "parallel_for count exceeds the signed index range");
    }
    const I count = static_cast<I>(n);
    detail::ExceptionSink sink;
    detail::parallel_loop(
        count,
        [&](I& i) {
            sink.run(static_cast<std::uintmax_t>(i), [&] {
                f(i);
            });
        },
        detail::ScheduleTag<S>{});
    sink.rethrow_if_failed();
}

/// @param total Nonnegative range length.
/// @param parts Positive number of partitions.
/// @param part Partition boundary index in [0, parts].
/// @return The boundary floor(total * part / parts), computed with a widened product.
/// @throws std::invalid_argument If a partition argument is outside its stated range.
inline Idx chunk_begin(Idx total, int parts, int part) {
    if (total < 0 || parts <= 0 || part < 0 || part > parts)
    {
        mixdex::detail::fail<std::invalid_argument>("invalid partition bounds");
    }
    return static_cast<Idx>(static_cast<Count>(total) * part / parts);
}

}  // namespace mixdex
