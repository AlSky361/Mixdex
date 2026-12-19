/// @file scale.hpp
/// @brief Declares fitted numeric scaling.

#pragma once
#include <cstddef>
#include <span>
#include <vector>

#include "mixdex/data/dataset.hpp"

namespace mixdex {

/// @brief Identifies the interval used as the fitted scale.
enum class ScaleLevel : int {
    Iqr = 0,    // Interquartile range: q75 - q25.
    Idr = 1,    // Interdecile range: q90 - q10.
    Range = 2,  // Full range: max - min.
};

/// @brief Records a fitted center, width, and width selection.
struct ScaleParams {
    double median;     ///< Fitted center.
    double scale;      ///< Width of the selected interval.
    ScaleLevel level;  ///< Interval used to determine the width.
};

/// @brief Fits the median and first usable width in IQR, IDR, full-range order.
/// @details A positive finite width must keep scaled extrema and their difference finite.
/// @param values Finite values of one feature.
/// @param type Numeric quantile convention.
/// @return Fitted median, positive width and interval.
/// @throws std::invalid_argument If the sample is empty, nonfinite or constant, or type is invalid.
/// @throws std::length_error If the sample length exceeds the quantile index range.
/// @throws std::overflow_error If the full range overflows and neither shorter width is usable.
ScaleParams fit_scale_params(std::span<const double> values, NumericType type);

/// @param values Finite values of one feature.
/// @param type Numeric quantile convention.
/// @return Scaled values in the original order.
/// @throws std::invalid_argument If fitting rejects the sample or type.
/// @throws std::length_error If the sample length exceeds the quantile index range.
/// @throws std::overflow_error If fitting or scaling exceeds the finite double range.
/// @see fit_scale_params
std::vector<double> scale_feature(std::span<const double> values, NumericType type);

/// Own fitted scales; apply the same transform to stored and external rows.
class Scaler {
public:
    Scaler() = default;

    /// @param data Training dataset.
    /// @return A scaler owning one center and width per numeric feature.
    /// @throws std::invalid_argument If there are no rows or a column is constant.
    /// @throws std::overflow_error If a column's full range overflows and no shorter width is
    /// usable.
    static Scaler fit(const Dataset& data);

    /// @brief Applies fitted scales and returns a copy for a matching empty dataset.
    /// @param data Dataset with the fitted numeric feature count and order.
    /// @return A dataset with scaled numeric values and preserved schema, weights and dictionaries.
    /// @throws std::invalid_argument If the numeric feature count differs or rounding creates
    /// duplicate rows or disallowed constant columns.
    /// @throws std::overflow_error If a scaled value exceeds the finite double range.
    Dataset transform(const Dataset& data) const;

    /// @brief Applies fitted scales to a row-major numeric block.
    /// @param num Finite values with m * n_num() entries in fitted feature order.
    /// @param m Number of input rows.
    /// @return Row-major scaled numeric coordinates.
    /// @throws std::length_error If m * n_num() exceeds the range of size_t.
    /// @throws std::invalid_argument If the block length differs or a value is nonfinite.
    /// @throws std::overflow_error If a scaled value exceeds the finite double range.
    std::vector<double> transform_rows(std::span<const double> num, std::size_t m) const;

    /// @return The number of fitted numeric features.
    Idx n_num() const noexcept {
        return static_cast<Idx>(median_.size());
    }

    /// @return Borrowed fitted centers in numeric feature order.
    const std::vector<double>& medians() const noexcept {
        return median_;
    }

    /// @return Borrowed widths in numeric feature order.
    const std::vector<double>& scales() const noexcept {
        return scale_;
    }

    /// @return Borrowed width selections in numeric feature order.
    const std::vector<ScaleLevel>& levels() const noexcept {
        return level_;
    }

private:
    std::vector<double> median_;
    std::vector<double> scale_;
    std::vector<ScaleLevel> level_;
};

/// @param data Dataset used for both fitting and transformation.
/// @return The dataset with its numeric features scaled, or a copy if it has no rows.
/// @throws std::invalid_argument If fitting or dataset validation fails.
/// @throws std::overflow_error If fitting or scaling exceeds the finite double range.
/// @see Scaler::fit
/// @see Scaler::transform
Dataset scale(const Dataset& data);

}  // namespace mixdex
