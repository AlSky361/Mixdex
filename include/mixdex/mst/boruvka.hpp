/// @file boruvka.hpp
/// @brief Declares minimum spanning forest algorithms.

#pragma once
#include <vector>

#include "mixdex/utils/graph.hpp"

namespace mixdex {

/// Minimum spanning forest; exact weight ties use ordered endpoint IDs.
/// @param edges Edges with valid endpoints and non-NaN weights.
/// @param n Nonnegative vertex count.
/// @return Forest edges with the original vertex indices.
/// @throws std::invalid_argument If n is negative, an endpoint is out of range or a weight is NaN.
/// @throws std::length_error If the edge count exceeds the index range.
std::vector<Edge> boruvka(const std::vector<Edge>& edges, int n);

/// @brief Builds a minimum spanning forest using active graph edges.
/// @param g Graph whose logically removed edges are skipped.
/// @return Forest edges with the original vertex indices.
/// @throws std::invalid_argument If an active edge weight is NaN.
/// @throws std::length_error If the stored edge count exceeds the index range.
std::vector<Edge> boruvka(const Graph& g);

}  // namespace mixdex
