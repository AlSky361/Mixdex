/// @file mst_compare.hpp
/// @brief Declares comparisons for spanning forests.

#pragma once

#include <vector>

#include "mixdex/utils/graph.hpp"

namespace mixdex {

/// @brief Compares distinct unordered endpoint pairs, ignoring weights.
/// @param candidate Edges returned by the method under evaluation.
/// @param reference Reference edges.
/// @return The share of distinct reference edges found, or zero for an empty reference.
double mst_edge_recall(const std::vector<Edge>& candidate, const std::vector<Edge>& reference);

}  // namespace mixdex
