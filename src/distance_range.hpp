/// @file distance_range.hpp
/// @brief Provides floating-point range checks for distances.

#pragma once
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <limits>

namespace mixdex::detail {

inline constexpr double kFastRangeUpper = 0x1p256;   ///< Upper endpoint of the fast-path range.
inline constexpr double kFastRangeLower = 0x1p-256;  ///< Lower endpoint for inverse weight sums.

/// @param inv_weight_sum Reciprocal of the total weight.
/// @param weighted Whether explicit weights are active.
/// @return Exponent of a power of two that bounds every feature weight.
inline int weight_bound_exponent(double inv_weight_sum, bool weighted) noexcept {
    if (!weighted)
    {
        return 0;
    }
    const double below = std::nextafter(inv_weight_sum, 0.0);
    assert(below > 0.0);
    int exponent = 0;
    std::frexp(below, &exponent);
    return 1 - exponent;
}

/// @param count Number of terms, representable in 32 bits.
/// @param exponent Binary exponent of the term bound.
/// @param inv_weight_sum Scaling factor for the sum.
/// @return Whether the bounded sum and its scaled value are finite.
inline bool dyadic_sum_fits(std::size_t count, int exponent, double inv_weight_sum) noexcept {
    const double upper = std::ldexp(static_cast<double>(count), exponent);
    return std::isfinite(upper) && std::isfinite(upper * inv_weight_sum);
}

/// @param max_delta Largest numeric difference in the input range.
/// @param dimensions Number of terms in the distance.
/// @param inv_weight_sum Scaling factor for the distance sum.
/// @param weighted Whether explicit weights are active.
/// @return Whether the fast distance and node radii fit in finite double values.
/// The fast range needs at most 31 count + 258 difference + 257 weight + 256 inverse bits.
inline bool distance_range_fits(double max_delta,
                                std::size_t dimensions,
                                double inv_weight_sum,
                                bool weighted) noexcept {
    if (!std::isfinite(max_delta))
    {
        return false;
    }
    if (max_delta <= kFastRangeUpper && inv_weight_sum >= kFastRangeLower &&
        inv_weight_sum <= kFastRangeUpper)
    {
        return true;
    }
    int exponent = 0;
    std::frexp(std::max(1.0, max_delta), &exponent);
    if (exponent + 1 >= std::numeric_limits<double>::max_exponent)
    {
        return false;
    }
    return dyadic_sum_fits(
        dimensions, exponent + 1 + weight_bound_exponent(inv_weight_sum, weighted), inv_weight_sum);
}

/// @param numeric_sum Accumulated numeric contribution before normalization.
/// @param categories Number of remaining categorical terms.
/// @param inv_weight_sum Scaling factor for the distance sum.
/// @param weighted Whether explicit weights are active.
/// @return Whether the inputs allow a finite sum and a finite normalized result.
inline bool distance_tail_fits(double numeric_sum,
                               std::size_t categories,
                               double inv_weight_sum,
                               bool weighted) noexcept {
    int exponent = 0;
    std::frexp(numeric_sum, &exponent);
    return dyadic_sum_fits(categories + 1,
                           std::max(exponent, weight_bound_exponent(inv_weight_sum, weighted)),
                           inv_weight_sum);
}

}  // namespace mixdex::detail
