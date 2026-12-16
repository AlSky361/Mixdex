/// @file dt_boruvka.hpp
/// @brief Declares dual-tree Boruvka and its traversal statistics.

#pragma once

#include <vector>

#include "mixdex/index/ball_tree/ball_tree.hpp"
#include "mixdex/utils/aliases.hpp"
#include "mixdex/utils/graph.hpp"

namespace mixdex {

/// Deterministic mode resolves ties by (weight, min(u,v), max(u,v)) across threads.
/// Otherwise equal-bound candidates may be pruned; the MST remains minimal,
/// but its tied edges can vary with thread scheduling.
/// @param tree Search tree defining the graph and its distance.
/// @param deterministic Resolve equal-weight edges by endpoint order across threads.
/// @return Minimum spanning forest edges.
/// @throws std::overflow_error If a traversal counter overflows.
std::vector<Edge> dual_tree_boruvka(const BallTree& tree, bool deterministic = true);

/// @brief Counts work across all dual-tree Boruvka rounds.
struct DTBoruvkaStats {
    Count total_calls = 0;    ///< Node pairs visited by the recursive traversal.
    Count pruned_calls = 0;   ///< Node pairs discarded by the bound.
    Count zero_lb_calls = 0;  ///< Visits whose node-pair lower bound is zero.
    Count leaf_pairs = 0;     ///< Pairs of leaves selected for candidate checks.
    Count metric_calls = 0;   ///< Exact point-pair distance evaluations.
    Count fast_skipped = 0;   ///< Point pairs pruned using core distances alone.
    int iterations = 0;       ///< Number of reported Boruvka rounds.

    /// @return The pruned fraction of all visits, or zero if no visit was recorded.
    double pruned_ratio() const noexcept {
        return total_calls > 0
                   ? static_cast<double>(pruned_calls) / static_cast<double>(total_calls)
                   : 0.0;
    }

    /// @return The fraction of visits with a zero bound, or zero if no visit was recorded.
    double zero_lb_ratio() const noexcept {
        return total_calls > 0
                   ? static_cast<double>(zero_lb_calls) / static_cast<double>(total_calls)
                   : 0.0;
    }
};

/// @brief Contains the spanning forest and traversal statistics.
struct DTBoruvkaResult {
    std::vector<Edge> edges;  ///< Spanning forest edges.
    DTBoruvkaStats stats;     ///< Counters from this run.
};

/// @brief Builds the spanning forest while collecting traversal counters.
/// @param tree Search tree defining the graph and its distance.
/// @param deterministic Resolve equal-weight edges by endpoint order across threads.
/// @return Edges and counters over all completed rounds.
/// @throws std::overflow_error If a traversal counter overflows.
DTBoruvkaResult dual_tree_boruvka_with_stats(const BallTree& tree, bool deterministic = true);

}  // namespace mixdex
