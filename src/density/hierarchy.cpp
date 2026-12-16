/// @file hierarchy.cpp

#include "mixdex/density/hierarchy.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "mixdex/density/core/core.hpp"
#include "mixdex/index/ball_tree/ball_tree.hpp"
#include "mixdex/index/graph/find_k/find_k.hpp"
#include "mixdex/index/graph/knn_graph/knn_graph.hpp"
#include "mixdex/mst/boruvka.hpp"
#include "mixdex/mst/dt_boruvka.hpp"
#include "mixdex/utils/aliases.hpp"
#include "mixdex/utils/exceptions.hpp"
#include "mixdex/utils/uf.hpp"

namespace mixdex {

namespace {

Graph automatic_graph(MutualReachabilitySearch& search,
                      const std::vector<double>& core,
                      int m_pts,
                      int k_max) {
    if (k_max < m_pts)
    {
        mixdex::detail::fail<std::invalid_argument>(
            "hdbscan Approximate: sqrt(n)=" + std::to_string(k_max) + " < m_pts=" +
            std::to_string(m_pts) + "; automatic k_opt selection is unavailable. Use Exact.");
    }

    // Reuse mutual-reachability neighbor lists while searching prefix connectivity.
    search.set_core_dist(core);
    const auto selected = auto_select_k(search, m_pts, k_max, constants::kApproxKMargin);
    if (!selected)
    {
        mixdex::detail::fail<std::invalid_argument>(
            "hdbscan Approximate: kNN graph is disconnected for every k <= sqrt(n)=" +
            std::to_string(k_max) +
            " (automatic k_opt selection found no connected graph). For an exact MST, use Exact.");
    }
    return graph_from_knn_lists(selected->lists, selected->k_opt);
}

Graph explicit_graph(MutualReachabilitySearch& search,
                     const std::vector<double>& core,
                     int m_pts,
                     int k_max,
                     int k_opt) {
    if (k_opt < m_pts)
    {
        mixdex::detail::fail<std::invalid_argument>(
            "hdbscan Approximate: k_opt=" + std::to_string(k_opt) +
            " < m_pts=" + std::to_string(m_pts) +
            ". k_opt must be in [m_pts, sqrt(n)=" + std::to_string(k_max) + "]");
    }
    if (k_opt > k_max)
    {
        mixdex::detail::fail<std::invalid_argument>(
            "hdbscan Approximate: k_opt=" + std::to_string(k_opt) +
            " > sqrt(n)=" + std::to_string(k_max) + ". For an exact MST, use Exact.");
    }

    search.set_core_dist(core);
    auto graph = build_knn_graph(search, k_opt);
    if (!graph.is_connected())
    {
        const auto components = graph.compute_components();
        const int count = *std::max_element(components.begin(), components.end()) + 1;
        mixdex::detail::fail<std::invalid_argument>(
            "hdbscan Approximate: kNN graph at k_opt=" + std::to_string(k_opt) +
            " is disconnected (components: " + std::to_string(count) +
            "); its spanning forest is not a tree. Increase k_opt (at most sqrt(n)=" +
            std::to_string(k_max) + "), omit k_opt for automatic selection, or use Exact.");
    }
    return graph;
}

}  // namespace

DensityHierarchy::DensityHierarchy(const Dataset& data,
                                   int m_pts,
                                   HDBSCANMode mode,
                                   SearchMethod method,
                                   int leaf_size,
                                   int k_opt,
                                   bool deterministic_mst) :
    m_pts_(m_pts) {
    if (m_pts < 1)
    {
        mixdex::detail::fail<std::invalid_argument>("DensityHierarchy: m_pts must be >= 1");
    }
    const int n = data.n_rows();
    if (n == 0)
    {
        return;
    }

    switch (mode)
    {
        case HDBSCANMode::Exact: {
            if (method != SearchMethod::BallTree)
            {
                mixdex::detail::fail<std::invalid_argument>(
                    "hdbscan Exact: DTBoruvka requires "
                    "SearchMethod::BallTree; got a different neighbor search method.");
            }
            BallTree tree(data, leaf_size, BallTree::Summaries::SearchOnly);
            core_ = mixdex::core_distances(tree, m_pts);
            tree.set_core_dist(core_);
            mst_ = dual_tree_boruvka(tree, deterministic_mst);
            break;
        }

        case HDBSCANMode::Approximate: {
            auto search = make_mreach_search(data, method, leaf_size);
            core_ = mixdex::core_distances(*search, m_pts);
            const int k_max = static_cast<int>(std::sqrt(static_cast<double>(n)));
            const auto graph = k_opt == constants::kKUnset
                                   ? automatic_graph(*search, core_, m_pts, k_max)
                                   : explicit_graph(*search, core_, m_pts, k_max, k_opt);
            mst_ = boruvka(graph);
            break;
        }
        default:
            mixdex::detail::fail<std::invalid_argument>("invalid HDBSCAN mode");
    }
}

std::vector<int> DensityHierarchy::dbscan_star(double eps, int min_cluster_size) const {
    if (!(eps >= 0.0))
    {
        mixdex::detail::fail<std::invalid_argument>("dbscan_star: eps must be >= 0");
    }
    if (min_cluster_size < 1)
    {
        mixdex::detail::fail<std::invalid_argument>("dbscan_star: min_cluster_size must be >= 1");
    }

    const int n = this->n();
    UF uf(n);
    for (const Edge& e : mst_)
    {
        if (e.w <= eps)
        {
            uf.unite(e.u, e.v);
        }
    }

    std::vector<int> comp_size(n, 0);
    for (Idx i = 0; i < n; ++i)
    {
        if (core_[i] <= eps)
        {
            ++comp_size[uf.find_compress(i)];
        }
    }

    std::vector<int> labels(n, -1);
    std::vector<int> root_label(n, -1);
    int next = 0;
    for (Idx i = 0; i < n; ++i)
    {
        if (core_[i] > eps)
        {
            continue;
        }
        const int r = uf.find_compress(i);
        if (comp_size[r] < min_cluster_size)
        {
            continue;
        }
        if (root_label[r] < 0)
        {
            root_label[r] = next++;
        }
        labels[i] = root_label[r];
    }
    return labels;
}

}  // namespace mixdex
