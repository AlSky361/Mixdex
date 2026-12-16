/// @file bound_diagnostics.hpp
/// @brief Checks mutual-reachability bounds against every pair of leaf points.

#pragma once
#include <tuple>
#include <vector>

#include "mixdex/index/ball_tree/ball_tree.hpp"
#include "mixdex/utils/aliases.hpp"

namespace mixdex::detail {

/// Node IDs, point IDs, candidate lower bound, and measured distance.
using BoundViolation = std::tuple<int, int, int, int, double, double>;

/// @brief Checks point pairs in two leaves against a candidate bound.
/// @param tree Tree supplying leaf membership and distances.
/// @param query_leaf Query leaf ID.
/// @param reference_leaf Reference leaf ID.
/// @param bound Candidate distance lower bound.
/// @param[out] violations Pairs with smaller distances, appended in visit order.
inline void append_leaf_pair_violations(const BallTree& tree,
                                        Idx query_leaf,
                                        Idx reference_leaf,
                                        double bound,
                                        std::vector<BoundViolation>& violations) {
    const auto& query = tree.nodes()[query_leaf];
    const auto& reference = tree.nodes()[reference_leaf];
    const auto& indices = tree.indices();
    for (int q = query.low; q < query.high; ++q)
    {
        const int start = query_leaf == reference_leaf ? q + 1 : reference.low;
        for (int r = start; r < reference.high; ++r)
        {
            const Idx i = indices[q];
            const Idx j = indices[r];
            const double real = tree.call_metric(i, j);
            if (real < bound)
            {
                violations.emplace_back(query_leaf, reference_leaf, i, j, bound, real);
            }
        }
    }
}

/// @param tree Tree with mutual-reachability distances enabled.
/// @param lower_bound Function returning a candidate bound for a pair of node IDs.
/// @return Leaf point pairs whose measured distance is below the candidate bound.
template <class LowerBound>
std::vector<BoundViolation> check_mreach_leaf_bounds(const BallTree& tree, LowerBound lower_bound) {
    std::vector<BoundViolation> violations;
    const auto& nodes = tree.nodes();
    const int node_count = static_cast<int>(nodes.size());
    for (int qi = 0; qi < node_count; ++qi)
    {
        for (int ri = qi; ri < node_count; ++ri)
        {
            const auto& query = nodes[qi];
            const auto& reference = nodes[ri];
            if (!query.is_leaf() || !reference.is_leaf())
            {
                continue;
            }

            append_leaf_pair_violations(tree, qi, ri, lower_bound(qi, ri), violations);
        }
    }
    return violations;
}

}  // namespace mixdex::detail
