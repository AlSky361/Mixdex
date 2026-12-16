/// @file cond_tree.cpp

// Condensed-tree construction; flat-cluster extraction lives in cond_tree_extract.cpp.
#include "mixdex/algorithms/hdbscan/cond_tree.hpp"

#include <cassert>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cond_tree_internal.hpp"
#include "mixdex/utils/aliases.hpp"
#include "mixdex/utils/checked_arithmetic.hpp"
#include "mixdex/utils/constants.hpp"
#include "mixdex/utils/exceptions.hpp"
#include "mixdex/utils/graph.hpp"
#include "mixdex/utils/numeric_validation.hpp"
#include "mixdex/utils/rollback_uf.hpp"

using namespace mixdex::constants;

namespace mixdex {
namespace {

using Step = std::pair<std::size_t, std::size_t>;  // Half-open range [i, j) of equal-weight edges.

// Connectivity searches exclude self-loops.
Graph build_graph(const std::vector<Edge>& edges, int n, std::vector<int>& self_edges) {
    Graph g(n);
    for (const auto& e : edges)
    {
        if (e.u != e.v)
        {
            g.add_edge(e.u, e.v, e.w);
        }
        else if (!self_edges.empty())
        {
            ++self_edges[e.u];
        }
    }
    return g;
}

// Missing links occupy the first cut at inverse distance zero.
std::vector<Edge> complete_forest(const std::vector<Edge>& input, Graph& graph) {
    const int n = graph.n();
    if (n < 2 || graph.get_edges().size() >= static_cast<std::size_t>(n - 1))
    {
        return {};
    }

    const std::vector<int> component = graph.compute_components();
    std::vector<bool> linked(n, false);
    linked[component.front()] = true;
    std::vector<Edge> edges;
    for (Idx i = 1; i < n; ++i)
    {
        if (!linked[component[i]])
        {
            edges.emplace_back(0, i, kInf);
            linked[component[i]] = true;
        }
    }
    detail::checked_index_size(input.size() + edges.size());
    for (const Edge& link : edges)
    {
        graph.add_edge(link.u, link.v, link.w);
    }
    edges.insert(edges.end(), input.begin(), input.end());
    return edges;
}

// Group descending edges by equal weight.
std::vector<Step> group_equal_weight_edges(const std::vector<Edge>& edges) {
    std::vector<Step> steps;
    std::size_t i = 0;
    while (i < edges.size())
    {
        const double w = edges[i].w;
        std::size_t j = i;
        while (j < edges.size() && f_equal(edges[j].w, w))
        {
            ++j;
        }
        steps.emplace_back(i, j);
        i = j;
    }
    return steps;
}

// Merge from light to heavy; undo_log[k] restores the state before group k.
std::vector<std::size_t> build_undo_log(const std::vector<Edge>& edges,
                                        const std::vector<Step>& steps,
                                        RollbackUF& uf) {
    std::vector<std::size_t> undo_log(steps.size());
    for (std::size_t k = steps.size(); k-- > 0;)
    {
        undo_log[k] = uf.snapshot();
        for (std::size_t e = steps[k].first; e < steps[k].second; ++e)
        {
            const Edge& edge = edges[e];
            if (edge.u != edge.v)
            {
                uf.unite(edge.u, edge.v);
            }
        }
    }
    return undo_log;
}

// Reserve up to 2n-1 clusters: push_back must not invalidate member references.
std::vector<std::vector<int>> make_cluster_members(int n) {
    std::vector<std::vector<int>> cl_members;
    cl_members.reserve(2 * static_cast<std::size_t>(n));
    cl_members.emplace_back(static_cast<std::size_t>(n));
    std::iota(cl_members[0].begin(), cl_members[0].end(), 0);
    return cl_members;
}

void remove_step_edges(Graph& g,
                       const std::vector<Edge>& edges,
                       const Step& s,
                       std::vector<int>& self_edges) {
    for (std::size_t k = s.first; k < s.second; ++k)
    {
        const Edge& edge = edges[k];
        if (edge.u != edge.v)
        {
            g.remove_edge(edge.u, edge.v);
        }
        else if (!self_edges.empty())
        {
            --self_edges[edge.u];
        }
    }
}

// Skip shed endpoints: they no longer belong to live clusters.
std::unordered_set<int> collect_affected_clusters(const std::vector<Edge>& edges,
                                                  const Step& s,
                                                  const std::vector<int>& cluster,
                                                  const std::vector<char>& shed) {
    std::unordered_set<int> affected;
    for (std::size_t k = s.first; k < s.second; ++k)
    {
        const auto& e = edges[k];
        // A live edge joins two points in the same component before the cut.
        assert(shed[e.u] == shed[e.v]);
        if (shed[e.u])
        {
            continue;
        }
        affected.insert(cluster[e.u]);
        if (e.u != e.v)
        {
            affected.insert(cluster[e.v]);
        }
    }
    return affected;
}

// Member views for affected clusters.
detail::ClusterPoints collect_cluster_points(const std::unordered_set<int>& affected,
                                             const std::vector<std::vector<int>>& cl_members,
                                             int n) {
    detail::ClusterPoints cluster_points;
    for (int cl_id : affected)
    {
        const Idx idx = cl_id - n;
        assert(idx >= 0 && idx < static_cast<int>(cl_members.size()));
        cluster_points.emplace(cl_id, &cl_members[idx]);
    }
    return cluster_points;
}

}  // namespace

void build_condensed_tree(const std::vector<Edge>& reversed_mst_edges,
                          int n,
                          int min_cluster_size,
                          const std::vector<double>& core,
                          std::vector<CondRow>& rows,
                          std::vector<double>& lambda_birth,
                          int& next_cl,
                          std::vector<int>& final_cluster) {
    if (n < 0 || min_cluster_size < 1)
    {
        mixdex::detail::fail<std::invalid_argument>(detail::kInvalidCondensedSize);
    }
    if (n == std::numeric_limits<int>::max())
    {
        mixdex::detail::fail<std::length_error>("no room for cluster IDs");
    }
    if (core.size() != static_cast<std::size_t>(n))
    {
        mixdex::detail::fail<std::invalid_argument>("core distance count must match vertex count");
    }
    for (double value : core)
    {
        detail::check_core_value(value);
    }
    detail::checked_index_size(reversed_mst_edges.size());
    for (const auto& e : reversed_mst_edges)
    {
        detail::check_edge_vertices(e, n);
        if (std::isnan(e.w) || e.w < 0)
        {
            mixdex::detail::fail<std::invalid_argument>("distance must be nonnegative and not NaN");
        }
    }
    std::vector<int> self_edges(min_cluster_size == 1 ? n : 0);
    Graph g = build_graph(reversed_mst_edges, n, self_edges);
    const auto completed = complete_forest(reversed_mst_edges, g);
    const auto& edges = completed.empty() ? reversed_mst_edges : completed;
    RollbackUF uf(n);
    const std::vector<Step> steps = group_equal_weight_edges(edges);
    const std::vector<std::size_t> undo_log = build_undo_log(edges, steps, uf);

    rows.clear();
    lambda_birth.clear();
    next_cl = n + 1;
    lambda_birth.push_back(0.0);

    std::vector<int> cluster(n, n);
    std::vector<char> shed(static_cast<std::size_t>(n), 0);
    std::vector<std::vector<int>> cl_members = make_cluster_members(n);
    const std::size_t cl_capacity0 = cl_members.capacity();

    for (std::size_t step_idx = 0; step_idx < steps.size(); ++step_idx)
    {
        const Step& s = steps[step_idx];
        const double w = edges[s.first].w;
        const double lambda = (w > kEpsZero ? 1.0 / w : kInf);

        remove_step_edges(g, edges, s, self_edges);
        uf.rollback_to(undo_log[step_idx]);

        const std::unordered_set<int> affected = collect_affected_clusters(edges, s, cluster, shed);
        detail::CondTreeState st{
            edges,
            n,
            min_cluster_size,
            self_edges,
            g,
            uf,
            cluster,
            cl_members,
            rows,
            lambda_birth,
            next_cl,
            shed
        };
        const detail::StepInfo step{s.first, s.second, lambda};

        if (!detail::try_fast_path(st, step, affected))
        {
            detail::slow_path(st, step, collect_cluster_points(affected, cl_members, n));
        }
    }
    assert(cl_members.capacity() == cl_capacity0 && "cl_members reallocated");
    (void)cl_capacity0;
    final_cluster = cluster;
}

}  // namespace mixdex
