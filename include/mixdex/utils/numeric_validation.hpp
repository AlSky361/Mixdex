/// @file numeric_validation.hpp
/// @brief Provides numeric input validation.

#pragma once
#include <cmath>
#include <span>
#include <stdexcept>

#include "mixdex/utils/exceptions.hpp"

namespace mixdex::detail {

/// @param values Coordinates to validate.
/// @param message Diagnostic for the first nonfinite value.
/// @throws std::invalid_argument If any coordinate is NaN or infinite.
inline void require_finite(std::span<const double> values, const char* message) {
    for (double value : values)
    {
        if (!std::isfinite(value))
        {
            mixdex::detail::fail<std::invalid_argument>(message);
        }
    }
}

/// @param count Number of supplied core distances.
/// @param rows Indexed row count.
/// @throws std::invalid_argument If the lengths differ.
inline void check_core_count(std::size_t count, std::size_t rows) {
    if (count != rows)
    {
        mixdex::detail::fail<std::invalid_argument>("one core distance per row is required");
    }
}

/// @param value Core distance to validate.
/// @throws std::invalid_argument If the distance is negative or nonfinite.
inline void check_core_value(double value) {
    if (!std::isfinite(value) || value < 0)
    {
        mixdex::detail::fail<std::invalid_argument>(
            "core distances must be finite and nonnegative");
    }
}

}  // namespace mixdex::detail
