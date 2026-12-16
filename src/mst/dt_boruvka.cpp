/// @file dt_boruvka.cpp

// Method references: docs/references.md#spanning-trees-and-dual-tree-search
#include "dt_boruvka_internal.hpp"

namespace mixdex {
namespace {

DTBoruvkaStats statistics(const detail::ThreadCounters& c, int iterations) {
    DTBoruvkaStats result;
    result.total_calls = c.total_calls;
    result.pruned_calls = c.pruned_calls;
    result.zero_lb_calls = c.zero_lb_calls;
    result.leaf_pairs = c.leaf_pairs;
    result.metric_calls = c.metric_calls;
    result.fast_skipped = c.fast_skipped;
    result.iterations = iterations;
    return result;
}

std::vector<Edge> build_mst(const BallTree& tree, bool deterministic, DTBoruvkaStats* stats) {
    const int n = tree.n_rows();
    if (n == 0)
    {
        return {};
    }
    std::vector<Edge> edges;
    edges.reserve(n - 1);
    detail::DTBState state(tree, deterministic);
    detail::ThreadCounters counts;
    int iteration = 0;
    while (static_cast<int>(edges.size()) < n - 1)
    {
        detail::boruvka_iteration(state);
        counts = detail::total_counters(state.counters);
        const int added = state.merge_and_collect(edges);
        if (added == 0)
        {
            break;
        }
        ++iteration;
    }
    if (stats)
    {
        *stats = statistics(counts, iteration);
    }
    return edges;
}

}  // namespace

std::vector<Edge> dual_tree_boruvka(const BallTree& tree, bool deterministic) {
    return build_mst(tree, deterministic, nullptr);
}

DTBoruvkaResult dual_tree_boruvka_with_stats(const BallTree& tree, bool deterministic) {
    DTBoruvkaResult result;
    result.edges = build_mst(tree, deterministic, &result.stats);
    return result;
}

}  // namespace mixdex
