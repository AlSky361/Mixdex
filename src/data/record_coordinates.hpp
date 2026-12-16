/// @file record_coordinates.hpp
/// @brief Defines the binary cuts used by both record preparation APIs.

#pragma once

#include <cstddef>
#include <cstdint>

#include "mixdex/utils/aliases.hpp"

namespace mixdex::detail {

/// @param position Valid position on an even cycle.
/// @param cut First position of the half-cycle.
/// @param half Number of positions on each side of the cut.
/// @return Membership in [cut, cut + half).
constexpr Code cyclic_bit(std::int64_t position, std::int64_t cut, std::int64_t half) noexcept {
    return static_cast<Code>(position >= cut && position - cut < half);
}

/// @param rank Zero-based ordinal level.
/// @param cut Index of the gap between two adjacent levels.
/// @return Whether the level lies above the gap.
constexpr Code ordinal_bit(std::size_t rank, std::size_t cut) noexcept {
    return static_cast<Code>(cut < rank);
}

}  // namespace mixdex::detail
