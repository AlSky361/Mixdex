/// @file cond_tree.hpp
/// @brief Declares condensed clustering tree operations.

#pragma once
#include <vector>

#include "mixdex/utils/graph.hpp"

namespace mixdex {

/// @brief Records an edge in the condensed hierarchy.
/// Point IDs are below n; cluster IDs start at n.
struct CondRow {
    int parent_cl;      ///< ID of the containing cluster.
    int child_cl;       ///< ID of the departing point or child cluster.
    double lambda;      ///< Inverse distance at which the child leaves the parent.
    int child_cl_size;  ///< One for a point; cluster size otherwise.
};

/// Prune branches below min_cluster_size while recording point departures.
/// @param reversed_mst_edges MST or minimum spanning forest and self edges ordered by
/// nonincreasing distance. Separate components meet at inverse distance zero.
/// @param n Number of points.
/// @param min_cluster_size Positive minimum branch size. A singleton requires an active self-edge.
/// @param core One finite, nonnegative core distance per point.
/// @param[out] rows Condensed hierarchy edges.
/// @param[out] lambda_birth Cluster birth levels indexed relative to n.
/// @param[out] next_cl First unused cluster ID.
/// @param[out] final_cluster Last cluster containing each point.
/// @throws std::invalid_argument If sizes, core distances, edge endpoints or weights are invalid.
/// @throws std::length_error If the cluster IDs do not fit in the index type.
void build_condensed_tree(const std::vector<Edge>& reversed_mst_edges,
                          int n,
                          int min_cluster_size,
                          const std::vector<double>& core,
                          std::vector<CondRow>& rows,
                          std::vector<double>& lambda_birth,
                          int& next_cl,
                          std::vector<int>& final_cluster);

/// Select clusters by excess of mass; labels -1 denote noise.
/// @param rows Condensed hierarchy edges.
/// @param lambda_birth Cluster birth levels indexed relative to n.
/// @param n Number of points.
/// @param next_cl First unused cluster ID.
/// @param final_cluster Last cluster containing each point, or -1 for an unassigned point.
/// @param[out] out_labels One label per point; -1 marks noise.
/// @param[out] out_stabilities One stability per label present in out_labels.
/// @throws std::invalid_argument If hierarchy dimensions or IDs are inconsistent.
void extract_clusters(const std::vector<CondRow>& rows,
                      const std::vector<double>& lambda_birth,
                      int n,
                      int next_cl,
                      const std::vector<int>& final_cluster,
                      std::vector<int>& out_labels,
                      std::vector<double>& out_stabilities);

}  // namespace mixdex
