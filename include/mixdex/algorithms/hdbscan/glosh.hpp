/// @file glosh.hpp
/// @brief Declares GLOSH outlier scoring.

#pragma once
#include <vector>

#include "mixdex/algorithms/hdbscan/cond_tree.hpp"

namespace mixdex {

/// GLOSH outlier scores from point departures and cluster density levels.
/// @param core_dist Core distances in point order.
/// @param rows Condensed hierarchy edges.
/// @param cl_parent Parent by cluster offset, with -1 at the root.
/// @param n Number of points.
/// @param next_cl First unused cluster ID.
/// @return One GLOSH score per point.
/// @throws std::invalid_argument If hierarchy dimensions or IDs are inconsistent.
std::vector<double> compute_glosh(const std::vector<double>& core_dist,
                                  const std::vector<CondRow>& rows,
                                  const std::vector<int>& cl_parent,
                                  int n,
                                  int next_cl);

}  // namespace mixdex
