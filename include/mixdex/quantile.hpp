/// @file quantile.hpp
/// @brief Declares quantile estimators and selection methods.

#pragma once
#include <span>
#include <stdexcept>
#include <vector>

#include "mixdex/data/feature.hpp"
#include "mixdex/utils/exceptions.hpp"

namespace mixdex {

/// @brief Selects the sample quantile estimator.
enum class QuantileMethod {
    InvertedCDF,
    MedianUnbiased
};

/// @brief Computes q quantiles in O(q) without scanning the sample.
/// @param x_sorted Finite values in ascending order. Length must fit int.
/// @param ps Finite probabilities in [0, 1]. A nonempty request needs a nonempty sample.
/// @param method Sample quantile estimator.
/// @return Quantiles in request order.
/// @throws std::length_error If the sample exceeds the index range.
/// @throws std::invalid_argument If the request is invalid or an accessed value is nonfinite.
std::vector<double> quantiles(std::span<const double> x_sorted,
                              const std::vector<double>& ps,
                              QuantileMethod method);

/// @brief Selects quantiles without sorting the full sample.
/// @param[in,out] x_work Finite values. Length must fit int. May reorder after validation.
/// @param ps Finite probabilities in [0, 1]. A nonempty request needs a nonempty sample.
/// @param method Sample quantile estimator.
/// @return Quantiles in request order.
/// @details For n values, q requests and r distinct ranks, expected O(n + nr + q log q)
/// time and O(q) extra storage.
/// @throws std::length_error If the sample exceeds the index range.
/// @throws std::invalid_argument If the request is invalid or any sample value is nonfinite.
std::vector<double> quantiles_select(std::span<double> x_work,
                                     const std::vector<double>& ps,
                                     QuantileMethod method);

/// @param type Numeric feature convention.
/// @return The median-unbiased estimator for continuous data or inverted CDF for discrete data.
/// @throws std::invalid_argument If type is unrecognized.
constexpr QuantileMethod method_for(NumericType type) {
    switch (type)
    {
        case NumericType::Continuous:
            return QuantileMethod::MedianUnbiased;
        case NumericType::Discrete:
            return QuantileMethod::InvertedCDF;
    }
    mixdex::detail::fail<std::invalid_argument>("unknown numeric type");
}

}  // namespace mixdex
