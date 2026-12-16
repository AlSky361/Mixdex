/// @file mreach.hpp
/// @brief Declares mutual-reachability distance.

#pragma once
#include <vector>

#include "mixdex/utils/aliases.hpp"

namespace mixdex {

/// @brief Computes the maximum of the two core distances and the pairwise distance.
/// @param core_dist Core distances indexed by row position.
/// @param i,j Valid row positions.
/// @param metric Callable for pairwise distance.
/// @return Mutual-reachability distance.
template <typename Metric>
double mreach_distance(const std::vector<double>& core_dist, Idx i, Idx j, Metric metric);

}  // namespace mixdex

#include "mixdex/density/mreach/mreach.ipp"
