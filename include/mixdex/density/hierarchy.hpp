/// @file hierarchy.hpp
/// @brief Declares reusable mutual-reachability hierarchies.

#pragma once
#include <vector>

#include "mixdex/data/dataset.hpp"
#include "mixdex/index/neighbours.hpp"
#include "mixdex/utils/constants.hpp"
#include "mixdex/utils/graph.hpp"

namespace mixdex {

/// @brief Selects a complete-graph or neighbor-graph MST.
enum class MSTMode {
    Exact,
    Approximate
};
using HDBSCANMode = MSTMode;  ///< MST selection used by the HDBSCAN interface.

/// Reuse core distances and a mutual-reachability MST for DBSCAN* cuts.
class DensityHierarchy {
public:
    /// @brief Computes core distances and builds the mutual-reachability forest.
    /// @param data Dataset used during construction.
    /// @param m_pts Positive core-distance rank counting the query row.
    /// @param mode Exact requires BallTree; Approximate uses a kNN graph.
    /// @param method Neighbor search implementation.
    /// @param leaf_size Positive leaf capacity for BallTree.
    /// @param k_opt Approximate graph degree from m_pts to floor(sqrt(n)), or kKUnset to select it
    /// automatically. Ignored in Exact mode.
    /// @param deterministic_mst Whether exact MST edges use deterministic tie-breaking.
    /// @throws std::invalid_argument If m_pts is not positive, or nonempty data have an invalid
    /// search configuration or a disconnected approximate graph.
    DensityHierarchy(const Dataset& data,
                     int m_pts,
                     HDBSCANMode mode,
                     SearchMethod method,
                     int leaf_size = constants::kDefaultLeafSize,
                     int k_opt = constants::kKUnset,
                     bool deterministic_mst = true);

    /// @return Number of rows represented in the hierarchy.
    int n() const noexcept {
        return static_cast<int>(core_.size());
    }

    /// @return Core neighborhood size used during construction, counting the query row.
    int m_pts() const noexcept {
        return m_pts_;
    }

    /// @return Borrowed core distances in dataset row order.
    const std::vector<double>& core_distances() const noexcept {
        return core_;
    }

    /// @return Borrowed minimum spanning forest edges.
    const std::vector<Edge>& mst_edges() const noexcept {
        return mst_;
    }

    /// @brief Cuts the mutual-reachability forest to label core components.
    /// @param eps Nonnegative distance cutoff, inclusive.
    /// @param min_cluster_size Positive minimum number of core rows per cluster.
    /// @return One label per input row, or -1 for noise.
    /// @throws std::invalid_argument If eps is negative or NaN, or min_cluster_size is not
    /// positive.
    std::vector<int> dbscan_star(double eps, int min_cluster_size = 1) const;

private:
    int m_pts_;
    std::vector<double> core_;
    std::vector<Edge> mst_;
};

}  // namespace mixdex
