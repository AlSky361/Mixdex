/// @file constants.hpp
/// @brief Declares shared constants and floating-point comparison helpers.

#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace mixdex::constants {

constexpr double kEpsZero = 1e-12;  ///< Default absolute comparison tolerance.
constexpr double kEpsEq = 1e-9;     ///< Default relative comparison tolerance.

constexpr double kInf = std::numeric_limits<double>::infinity();  ///< Positive infinity.

inline constexpr double kZeroLbEps = 1e-9;  ///< Counts near-zero bounds in MST diagnostics.

inline constexpr double kLofLrdRegularizer = 1e-10;  ///< Avoids a zero denominator in LOF density.

/// @brief Unit roundoff under round-to-nearest, u = epsilon/2.
/// @details The bound gamma_m = m*u/(1-m*u) uses m*u < 1.
/// @see Higham, Accuracy and Stability of Numerical Algorithms (2002).
/// https://nhigham.com/accuracy-and-stability-of-numerical-algorithms/
inline constexpr double kUnitRoundoff = std::numeric_limits<double>::epsilon() / 2.0;

inline constexpr int kBallBoundRoundingOps = 6;  ///< Legacy point-to-node rounding allowance.

inline constexpr int kKUnset = -1;  ///< Requests automatic k selection in Approximate mode.

/// @brief Multiplier applied to the smallest connected k, with the result capped at k_max.
inline constexpr double kApproxKMargin = 2.0;

inline constexpr int kNoiseLabel = -1;  ///< DBSCAN/HDBSCAN noise.
inline constexpr int kUnlabeled = -1;   ///< Unlabeled kNN input.

/// @brief Divisor in the type-8 quantile offset m(p) = (p + 1) / 3.
/// @see Hyndman and Fan (1996). https://doi.org/10.1080/00031305.1996.10473566
inline constexpr double kQuantileType8Divisor = 3.0;

/// @brief Probability levels for the interquartile, interdecile, and full ranges.
/// @details In order: minimum, Q10, Q25, median, Q75, Q90, maximum.
inline const std::vector<double> kScaleProbs{0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0};

/// @brief Relative tolerance for rejecting unusable scaling widths.
/// @details A width must exceed kScaleRelEps * max(abs(min), abs(max)).
inline constexpr double kScaleRelEps = 1e-12;

inline constexpr std::size_t kCacheLineBytes = 64;  ///< Chosen alignment for per-thread storage.
inline constexpr int kPairHashShift = 32;  ///< Separates vertex indices in edge-pair hashes.

inline constexpr int kTreeNodesPerLeafBound = 2;  ///< Initially reserved nodes per estimated leaf.
inline constexpr int kTreeNodesReserveSlack = 4;  ///< Additional nodes in the initial reservation.

inline constexpr double kDefaultRecordFieldWeight = 1.0;  ///< Weight before expansion.

constexpr int kDefaultLeafSize = 40;  ///< Default leaf capacity for indexed search.

// C++20 does not guarantee constexpr std::fabs.
/// @brief Tests exact equality, then compares finite values within a tolerance.
/// @param a First value.
/// @param b Second value.
/// @param rel_eps Tolerance relative to the larger magnitude.
/// @param abs_eps Absolute tolerance.
/// @return True for equal values, including equal infinities, or for finite values whose
/// absolute difference is within the larger tolerance.
inline bool f_equal(double a, double b, double rel_eps = kEpsEq, double abs_eps = kEpsZero) {
    if (a == b)
    {
        return true;
    }
    if (!std::isfinite(a) || !std::isfinite(b))
    {
        return false;
    }
    double diff = std::fabs(a - b);
    double scale = std::max(std::fabs(a), std::fabs(b));
    return diff <= std::max(rel_eps * scale, abs_eps);
}

/// @brief Tests whether a is near zero.
/// @param a Value to test.
/// @param eps Absolute tolerance.
/// @return Whether the absolute value is at most eps.
inline bool f_zero(double a, double eps = kEpsZero) {
    return std::fabs(a) <= eps;
}

}  // namespace mixdex::constants
