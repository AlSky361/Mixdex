/// @file dbscan.hpp
/// @brief Declares density-based clustering.

#pragma once
#include <vector>

#include "mixdex/data/dataset.hpp"
#include "mixdex/index/neighbours.hpp"
#include "mixdex/utils/constants.hpp"

namespace mixdex {

/// @brief Clusters rows by density using an existing search.
/// @param search Neighbor search over the input rows.
/// @param eps Nonnegative inclusive neighborhood radius.
/// @param min_pts Positive minimum neighborhood size, including the row itself.
/// @return One cluster label per row; -1 marks noise.
/// @throws std::invalid_argument If eps is negative or NaN, or min_pts is less than one.
std::vector<int> dbscan(const NeighbourSearch& search, double eps, int min_pts);

/// @brief Builds a search and clusters the dataset by density.
/// @param data Prepared input rows.
/// @param eps Nonnegative inclusive neighborhood radius.
/// @param min_pts Positive minimum neighborhood size, including the row itself.
/// @param method Search implementation.
/// @param leaf_size Positive tree leaf capacity; unused by exhaustive search.
/// @return One cluster label per row; -1 marks noise.
/// @throws std::invalid_argument If eps, min_pts, method or the applicable leaf size is invalid.
std::vector<int> dbscan(const Dataset& data,
                        double eps,
                        int min_pts,
                        SearchMethod method = SearchMethod::BallTree,
                        int leaf_size = constants::kDefaultLeafSize);

}  // namespace mixdex
