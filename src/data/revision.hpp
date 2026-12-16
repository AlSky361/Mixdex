/// @file revision.hpp
/// @brief Tracks dataset revisions without reusing an exhausted value.

#pragma once
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "mixdex/utils/exceptions.hpp"

namespace mixdex::detail {
/// @brief Sentinel for a saturated revision counter.
inline constexpr std::uint64_t kExhaustedRevision = std::numeric_limits<std::uint64_t>::max();

/// @param[in,out] revision Counter that saturates when no further revisions are available.
inline void advance_dataset_revision(std::uint64_t& revision) noexcept {
    if (revision != kExhaustedRevision)
    {
        ++revision;
    }
}

/// @param revision Current revision counter.
/// @return The value a reader can use to detect later dataset changes.
/// @throws std::length_error If the counter has reached its reserved limit.
inline std::uint64_t capture_dataset_revision(std::uint64_t revision) {
    if (revision == kExhaustedRevision)
    {
        mixdex::detail::fail<std::length_error>(
            "Dataset revision exhausted; use a copy of the dataset");
    }
    return revision;
}

}  // namespace mixdex::detail
