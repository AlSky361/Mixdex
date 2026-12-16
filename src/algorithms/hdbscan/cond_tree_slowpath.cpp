/// @file cond_tree_slowpath.cpp

#include <map>
#include <vector>

#include "cond_tree_internal.hpp"

namespace mixdex {
namespace detail {

namespace {

std::vector<std::vector<int>> retain_live_components(CondTreeState& st,
                                                     int cluster,
                                                     double lambda,
                                                     const std::vector<int>& points) {
    // A live cluster is a component before the cut and can only split.
    std::map<int, std::vector<int>> components;
    for (int p : points)
    {
        components[st.uf.find_root(p)].push_back(p);
    }

    std::vector<std::vector<int>> alive;
    for (auto& [root, component] : components)
    {
        if (component.size() >= static_cast<std::size_t>(st.min_cluster_size) &&
            (component.size() > 1 || st.self_edges[component.front()] > 0))
        {
            alive.push_back(std::move(component));
            continue;
        }
        for (int p : component)
        {
            shed_point(st, cluster, p, lambda);
        }
    }
    return alive;
}

}  // namespace

void slow_path(CondTreeState& st, const StepInfo& step, const ClusterPoints& cluster_points) {
    for (const auto& [cluster, points] : cluster_points)
    {
        auto alive = retain_live_components(st, cluster, step.lambda, *points);
        auto& members = st.cl_members[cluster - st.n];
        members.clear();
        members.shrink_to_fit();

        if (alive.size() == 1)
        {
            members = std::move(alive.front());  // Keep the continuing cluster ID.
            continue;
        }
        for (auto& component : alive)
        {
            append_child_cluster(st, cluster, step.lambda, std::move(component));
        }
    }
}

}  // namespace detail
}  // namespace mixdex
