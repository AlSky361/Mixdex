/// @file knn_outlier.hpp
/// @brief Declares nearest-neighbor outlier scoring.

#pragma once
#include <cstddef>
#include <span>
#include <vector>

#include "mixdex/index/neighbours.hpp"

namespace mixdex {

/// Distance to the kth other row; larger values indicate more isolated points.
/// @param search Search over the reference rows.
/// @param k Neighbor rank in [1, n_rows - 1].
/// @return One distance per indexed row.
/// @throws std::invalid_argument If k is outside the stated range.
std::vector<double> knn_distance_scores(const NeighbourSearch& search, int k);

/// @brief Scores external rows by their distance to the kth neighbor.
/// @param search Search supporting external queries.
/// @param num Scaled numeric queries in row-major order.
/// @param cat Encoded categorical queries in row-major order.
/// @param m Number of external rows.
/// @param k Neighbor rank in [1, n_rows].
/// @return One score per external row.
/// @throws std::invalid_argument If k or the query batch is invalid.
/// @throws std::length_error If a block size or the row count exceeds the supported range.
std::vector<double> knn_distance_scores(const NeighbourSearch& search,
                                        std::span<const double> num,
                                        std::span<const int> cat,
                                        std::size_t m,
                                        int k);

}  // namespace mixdex
