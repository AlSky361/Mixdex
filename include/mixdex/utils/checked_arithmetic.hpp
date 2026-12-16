/// @file checked_arithmetic.hpp
/// @brief Provides checked size arithmetic.

#pragma once
#include <atomic>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>

#include "mixdex/utils/aliases.hpp"
#include "mixdex/utils/exceptions.hpp"

namespace mixdex::detail {

/// Shared diagnostic for scalar and atomic counters.
inline constexpr char kCounterOverflowMessage[] = "counter overflow";

/// @param size Unsigned size to narrow.
/// @param message Diagnostic on failure.
/// @return The size represented as Idx.
/// @throws std::length_error If size exceeds the signed index range.
inline Idx checked_index_size(std::size_t size,
                              const char* message = "size exceeds the index range") {
    if (!std::in_range<Idx>(size))
    {
        mixdex::detail::fail<std::length_error>(message);
    }
    return static_cast<Idx>(size);
}

/// @param a,b Buffer dimensions.
/// @return Their product.
/// @throws std::length_error If the product exceeds the range of size_t.
inline std::size_t checked_size_product(std::size_t a, std::size_t b) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a)
    {
        mixdex::detail::fail<std::length_error>("buffer size overflow");
    }
    return a * b;
}

/// @param[in,out] value Accumulated count.
/// @param delta Amount to add.
/// @throws std::overflow_error If the result would wrap; value is unchanged.
inline void add_count(Count& value, Count delta = 1) {
    if (delta > std::numeric_limits<Count>::max() - value)
    {
        mixdex::detail::fail<std::overflow_error>(kCounterOverflowMessage);
    }
    value += delta;
}

/// @param[in,out] value Atomic counter incremented with relaxed ordering.
/// @throws std::overflow_error If the counter is already at its maximum.
inline void increment_count(std::atomic<Count>& value) {
    Count current = value.load(std::memory_order_relaxed);
    while (current < std::numeric_limits<Count>::max())
    {
        if (value.compare_exchange_weak(current, current + 1, std::memory_order_relaxed))
        {
            return;
        }
    }
    mixdex::detail::fail<std::overflow_error>(kCounterOverflowMessage);
}

}  // namespace mixdex::detail
