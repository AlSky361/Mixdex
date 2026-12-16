/// @file knn_graph.hpp
/// @brief Declares nearest-neighbor graph construction.

#pragma once
#include <utility>
#include <vector>

#include "mixdex/data/dataset.hpp"
#include "mixdex/utils/graph.hpp"

namespace mixdex {

/// @param search Stored-query search providing indexed neighbors and distances.
/// @param k Positive maximum number of neighbors requested per row.
/// @return An undirected graph with one edge for each returned neighbor.
template <typename Search>
Graph build_knn_graph(const Search& search, int k);

/// @param lists Neighbor lists in source row order, sorted by distance.
/// @param k Nonnegative maximum prefix length for each list.
/// @return The undirected graph of these prefixes in row and neighbor order.
inline Graph graph_from_knn_lists(const std::vector<std::vector<std::pair<int, double>>>& lists,
                                  int k);

/// @brief Materializes all unordered pairs in row-index order.
/// @param data Dataset whose row indices define the vertices.
/// @param core One core distance per row.
/// @param metric_distance Distance callable accepting two row indices; calls may be concurrent.
/// @return The complete graph edges weighted by mutual reachability.
/// @throws std::invalid_argument If core does not contain one value per row.
/// @throws std::length_error If the edge count exceeds the signed index or container limit.
template <typename Metric>
std::vector<Edge> build_full_mreach_edges(const Dataset& data,
                                          const std::vector<double>& core,
                                          Metric metric_distance);

}  // namespace mixdex

#include "mixdex/index/graph/knn_graph/knn_graph.ipp"
