/// @file cond_tree_internal.hpp
/// @brief Shares internal condensed tree operations.

#pragma once
#include <cstddef>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "mixdex/algorithms/hdbscan/cond_tree.hpp"
#include "mixdex/utils/aliases.hpp"
#include "mixdex/utils/exceptions.hpp"
#include "mixdex/utils/graph.hpp"
#include "mixdex/utils/rollback_uf.hpp"

namespace mixdex {

namespace detail {

/// Diagnostic shared by construction and condensed row validation.
inline constexpr char kInvalidCondensedSize[] = "invalid condensed-tree size";

#ifdef MIXDEX_PROFILE_FASTPATH
/// @brief Counts completed steps in clusters above the profiling size threshold.
struct FastPathProfile {
    Count hot_steps = 0;       ///< All profiled steps.
    Count multicluster = 0;    ///< Steps touching multiple clusters.
    Count multinonself = 0;    ///< Steps without exactly one non-loop edge.
    Count group_gt2 = 0;       ///< Steps with more than two edges in the group.
    Count self_unrelated = 0;  ///< Steps with a loop unrelated to the cut edge.
    Count cap_bothbig = 0;     ///< Steps without a usable bounded split.
    Count ok = 0;              ///< Steps handled by the bounded search.
    Count nonself_edges = 0;   ///< Total non-loop edges in multinonself steps.
    Count cluster_sizes = 0;   ///< Total affected sizes in multinonself steps.
};

/// @param reset Whether to clear the counters after taking the snapshot.
/// @return A synchronized snapshot of the counters.
FastPathProfile fast_path_profile(bool reset);
#endif

/// Validate hierarchy IDs before they are used as array indices.
/// @param rows Point departures and cluster births.
/// @param n Number of points and first cluster ID.
/// @param next_cl First unused cluster ID.
/// @return Number of cluster IDs in the range [n, next_cl).
inline int checked_condensed_rows(const std::vector<CondRow>& rows, int n, int next_cl) {
    if (n < 0 || next_cl < n)
    {
        mixdex::detail::fail<std::invalid_argument>(kInvalidCondensedSize);
    }
    for (const CondRow& row : rows)
    {
        if (row.parent_cl < n || row.parent_cl >= next_cl)
        {
            mixdex::detail::fail<std::invalid_argument>("condensed-tree parent ID out of range");
        }
        if (row.child_cl < 0 || row.child_cl >= next_cl)
        {
            mixdex::detail::fail<std::invalid_argument>("condensed-tree child ID out of range");
        }
        if (row.child_cl >= n && row.child_cl <= row.parent_cl)
        {
            mixdex::detail::fail<std::invalid_argument>(
                "condensed-tree cluster must follow its parent");
        }
    }
    return next_cl - n;
}

/// @brief Borrows the live state of one condensed-tree build.
struct CondTreeState {
    const std::vector<Edge>& edges;      ///< MST and self edges in nonincreasing weight order.
    int n;                               ///< Point count and offset of the first cluster ID.
    int min_cluster_size;                ///< Smallest component retained as a cluster.
    const std::vector<int>& self_edges;  ///< Active loops per point when counting singletons.
    Graph& g;                   ///< Active edges after the current weight group is removed.
    RollbackUF& uf;             ///< Connectivity as edges are removed in reverse order.
    std::vector<int>& cluster;  ///< Last cluster of each point, including shed points.
    std::vector<std::vector<int>>& cl_members;  ///< Membership indexed by cluster ID minus n.
    std::vector<CondRow>& rows;                 ///< Condensed edges emitted so far.
    std::vector<double>& lambda_birth;          ///< Birth levels indexed by cluster ID minus n.
    int& next_cl;                               ///< First unused cluster ID.
    std::vector<char>& shed;                    ///< Flags for points with an emitted departure.
};

/// @param[in,out] next First unused ID, advanced on success.
/// @return The allocated ID.
/// @throws std::length_error If next or its successor cannot be used.
inline int allocate_cluster_id(int& next) {
    if (next < 0 || next == std::numeric_limits<int>::max())
    {
        mixdex::detail::fail<std::length_error>("cluster ID range exhausted");
    }
    return next++;
}

/// @brief Describes the next group of equal-weight edges.
struct StepInfo {
    std::size_t i;  ///< Inclusive start in the sorted edge list.
    std::size_t j;  ///< Exclusive end in the sorted edge list.
    double lambda;  ///< Inverse weight, or infinity for near-zero weights.
};

/// Borrowed membership lists ordered by cluster ID for stable output.
using ClusterPoints = std::map<int, const std::vector<int>*>;

/// @brief Records a departure while retaining the point's final cluster for extraction.
/// @param[in,out] st Build state with no recorded departure for p.
/// @param cl_id Departing point's cluster ID.
/// @param p Point ID.
/// @param lambda Departure level.
inline void shed_point(CondTreeState& st, int cl_id, int p, double lambda) {
    st.rows.push_back({cl_id, p, lambda, 1});
    st.shed[p] = 1;
}

/// @brief Appends a child cluster and updates point-to-cluster assignments.
/// @param[in,out] st Build state.
/// @param parent Parent cluster ID.
/// @param lambda Birth level.
/// @param points Membership of the new child cluster.
inline void append_child_cluster(CondTreeState& st,
                                 int parent,
                                 double lambda,
                                 std::vector<int> points) {
    const int child = allocate_cluster_id(st.next_cl);
    st.rows.push_back({parent, child, lambda, static_cast<int>(points.size())});
    st.lambda_birth.push_back(lambda);
    st.cl_members.push_back(std::move(points));
    for (int p : st.cl_members.back())
    {
        st.cluster[p] = child;
    }
}

/// @brief Attempts to handle the step using a bounded search from a single cut.
/// @param[in,out] st Build state; unchanged on fallback.
/// @param step Current edge group.
/// @param affected_clusters Cluster IDs touched by the step.
/// @return Whether the step was completed.
bool try_fast_path(CondTreeState& st,
                   const StepInfo& step,
                   const std::unordered_set<int>& affected_clusters);

/// @brief Rebuilds the affected components for a general step.
/// @param[in,out] st Build state updated with resulting clusters and departures.
/// @param step Current edge group.
/// @param cluster_points Borrowed membership lists for the affected clusters.
void slow_path(CondTreeState& st, const StepInfo& step, const ClusterPoints& cluster_points);

}  // namespace detail
}  // namespace mixdex
