/// @file reserve_growth.hpp
/// @brief Provides geometric vector reservation.

#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>

namespace mixdex::detail {

/// @brief Reserves at least the requested capacity, doubling where possible.
/// @param[in,out] buffer Vector whose size is preserved.
/// @param required Minimum capacity after the call.
template <class T>
void reserve_growth(std::vector<T>& buffer, std::size_t required) {
    if (required <= buffer.capacity())
    {
        return;
    }
    const auto limit = buffer.max_size();
    const auto grown = buffer.capacity() <= limit / 2 ? 2 * buffer.capacity() : limit;
    buffer.reserve(std::max(required, grown));
}

}  // namespace mixdex::detail
