/// @file hdbscan.hpp
/// @brief Declares hierarchical density clustering.

#pragma once
#include <vector>

#include "mixdex/data/dataset.hpp"
#include "mixdex/density/hierarchy.hpp"
#include "mixdex/index/neighbours.hpp"
#include "mixdex/utils/constants.hpp"

namespace mixdex {

/// @brief Returns cluster labels and hierarchy outputs.
struct HDBSCANResult {
    std::vector<int> labels;                  ///< Cluster labels in row order; -1 denotes noise.
    std::vector<double> outlier_scores;       ///< GLOSH scores in row order.
    std::vector<double> cluster_stabilities;  ///< Indexed by nonnegative cluster label.
};

/// Build the density hierarchy, select clusters and compute GLOSH scores.
/// k_opt controls Approximate mode; kKUnset requests automatic selection.
/// @param data Prepared rows.
/// @param m_pts Positive core neighborhood size, including the row itself.
/// @param min_cluster_size Positive minimum number of rows in a cluster.
/// @param mode Complete-graph or neighbor-graph MST.
/// @param method Search implementation; exact mode requires BallTree.
/// @param leaf_size Positive tree leaf capacity.
/// @param k_opt Neighbor graph degree in approximate mode, or kKUnset for automatic selection.
/// @param deterministic_mst Whether exact MST construction resolves edge ties deterministically.
/// @return Cluster labels, fitted outlier scores, and selected cluster stabilities.
/// @note Empty input returns empty outputs before parameter validation.
/// @throws std::invalid_argument For invalid sizes, search settings or a disconnected approximate
/// graph.
/// @throws std::length_error If the cluster IDs do not fit in the index type.
HDBSCANResult hdbscan(const Dataset& data,
                      int m_pts,
                      int min_cluster_size,
                      HDBSCANMode mode,
                      SearchMethod method,
                      int leaf_size = constants::kDefaultLeafSize,
                      int k_opt = constants::kKUnset,
                      bool deterministic_mst = true);

}  // namespace mixdex
