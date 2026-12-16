/// @file knn_graph.ipp
/// @brief Builds graphs from neighbor lists and pairwise distances.

#pragma once
#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>

#include "mixdex/density/mreach/mreach.hpp"
#include "mixdex/index/graph/knn_graph/knn_graph.hpp"
#include "mixdex/utils/aliases.hpp"
#include "mixdex/utils/exceptions.hpp"
#include "mixdex/utils/graph.hpp"
#include "mixdex/utils/parallel.hpp"

namespace mixdex {

namespace detail {

/// @param n Nonnegative vertex count.
/// @return Number of unordered pairs of distinct vertices.
/// The product of two 32-bit indices fits a 64-bit counter.
constexpr Count complete_graph_pair_count(Idx n) noexcept {
    const auto rows = static_cast<Count>(n);
    return rows < 2 ? 0 : rows * (rows - 1) / 2;
}

}  // namespace detail

template <typename Search>
Graph build_knn_graph(const Search& search, int k) {
    const int n = search.n_rows();
    std::vector<std::vector<std::pair<int, double>>> local(n);

    parallel_for<Schedule::Static>(n, [&](Idx i) {
        local[i] = search.knn(i, k);
    });

    Graph g(n, k);
    for (Idx i = 0; i < n; ++i)
    {
        for (const auto& [j, w] : local[i])
        {
            g.add_edge(i, j, w);
        }
    }

    return g;
}

inline Graph graph_from_knn_lists(const std::vector<std::vector<std::pair<int, double>>>& lists,
                                  int k) {
    const int n = static_cast<int>(lists.size());
    Graph g(n, k);
    for (Idx i = 0; i < n; ++i)
    {
        const std::size_t take = std::min(static_cast<std::size_t>(k), lists[i].size());
        for (std::size_t t = 0; t < take; ++t)
        {
            g.add_edge(i, lists[i][t].first, lists[i][t].second);
        }
    }
    return g;
}

template <typename Metric>
std::vector<Edge> build_full_mreach_edges(const Dataset& data,
                                          const std::vector<double>& core,
                                          Metric metric_distance) {
    const int n = data.n_rows();
    if (core.size() != static_cast<std::size_t>(n))
    {
        mixdex::detail::fail<std::invalid_argument>("expected one core distance per row");
    }

    const Count edge_count = detail::complete_graph_pair_count(n);
    std::vector<Edge> edges;
    const Count max_edges = std::min<Count>(std::numeric_limits<Idx>::max(), edges.max_size());
    if (edge_count > max_edges)
    {
        mixdex::detail::fail<std::length_error>(
            "complete graph edge count exceeds the supported range");
    }
    if (edge_count == 0)
    {
        return edges;
    }
    edges.resize(static_cast<std::size_t>(edge_count));

    parallel_for<Schedule::Guided>(n - 1, [&](Idx i) {
        // Remove the suffix triangle to get the first edge of row i.
        auto edge = static_cast<std::size_t>(edge_count - detail::complete_graph_pair_count(n - i));
        for (Idx j = i + 1; j < n; ++j)
        {
            edges[edge++] = Edge(i, j, mreach_distance(core, i, j, metric_distance));
        }
    });

    return edges;
}

}  // namespace mixdex
