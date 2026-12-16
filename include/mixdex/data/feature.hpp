/// @file feature.hpp
/// @brief Declares feature kinds and input columns.

#pragma once

#include <cstddef>
#include <vector>

#include "mixdex/utils/aliases.hpp"

namespace mixdex {

/// @brief Selects the quantile convention for numeric features.
enum class NumericType {
    Continuous,
    Discrete
};

/// @brief Distinguishes numeric, scalar-category, and set-valued features.
enum class FeatureType {
    Numeric,
    Categorical,
    CategoricalSet
};

/// @brief Owns one numeric column and its quantile convention.
struct NumFeature {
    std::vector<double> array;                  ///< Values in dataset row order.
    NumericType type{NumericType::Continuous};  ///< Convention for fitting quantiles.

    /// @return Number of numeric rows in the source column.
    constexpr std::size_t size() const noexcept {
        return array.size();
    }
};

/// @brief Owns one column of scalar category codes.
struct CategoricalFeature {
    std::vector<Code> encoded;  ///< One fitted code per row in dataset order.

    /// @return Number of encoded rows in the source column.
    constexpr std::size_t size() const noexcept {
        return encoded.size();
    }
};

}  // namespace mixdex
