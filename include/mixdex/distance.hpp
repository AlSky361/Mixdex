/// @file distance.hpp
/// @brief Declares composite and bounded distance calculations.

#pragma once

#include "mixdex/data/dataset.hpp"
#include "mixdex/utils/aliases.hpp"

namespace mixdex {

// Kernels require valid row indices and complete queries matching the Dataset schema.
// Debug assertions check indices and block lengths; entry points validate query values.
// Recover intermediate overflow; an unrepresentable final distance remains +infinity.

/// @brief Computes the normalized sum of weighted L1, Hamming and Jaccard terms.
/// @param data Dataset providing coordinates and weights.
/// @param i,j Valid row positions.
/// @return Composite distance; infinity if the result is unrepresentable.
[[nodiscard]] double distance(const Dataset& data, Idx i, Idx j) noexcept;

/// @brief Computes the composite distance between an external row and an indexed row.
/// @param data Dataset providing coordinates and weights.
/// @param q Preprocessed row matching the dataset's schema and scale.
/// @param j Valid position of the indexed row.
/// @return Composite distance; infinity if the result is unrepresentable.
[[nodiscard]] double distance(const Dataset& data, const RowView& q, Idx j) noexcept;

/// @brief Stops after the numeric part when it already exceeds the cutoff.
/// @param data Dataset providing coordinates and weights.
/// @param q Preprocessed row matching the dataset's schema and scale.
/// @param j Valid position of the indexed row.
/// @param bound Cutoff in the normalized distance's units.
/// @return Exact distance at or below the cutoff; possibly a partial distance above it.
[[nodiscard]] double distance_bounded(const Dataset& data,
                                      const RowView& q,
                                      Idx j,
                                      double bound) noexcept;

/// @brief Computes the numeric contribution normalized by the total feature weight.
/// @param data Dataset providing coordinates and weights.
/// @param i,j Valid row positions.
/// @return Normalized numeric contribution.
[[nodiscard]] double distance_num_partial(const Dataset& data, Idx i, Idx j) noexcept;

}  // namespace mixdex
