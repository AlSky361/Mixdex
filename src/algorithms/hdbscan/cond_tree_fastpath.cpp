/// @file cond_tree_fastpath.cpp

#include <algorithm>
#include <cassert>
#ifdef MIXDEX_PROFILE_FASTPATH
#include <array>
#include <mutex>
#endif
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "cond_tree_internal.hpp"

namespace mixdex::detail {

namespace {

constexpr std::size_t kMaxSingleCutGroupSize = 2;

enum class CutOutcome {
    Multicluster,
    NonSingleLink,
    LargeGroup,
    UnrelatedLoop,
    NoSplit,
    Applied
};

struct CutGroup {
    const Edge* link = nullptr;
    const Edge* loop = nullptr;
    std::size_t link_count = 0;
};

CutGroup classify_cut_group(std::span<const Edge> edges) {
    CutGroup result;
    for (const Edge& edge : edges)
    {
        if (edge.u == edge.v)
        {
            result.loop = &edge;
        }
        else
        {
            result.link = &edge;
            ++result.link_count;
        }
    }
    return result;
}

#ifdef MIXDEX_PROFILE_FASTPATH
constexpr std::size_t kProfileClusterSize = 50;
// Counter order follows CutOutcome.
constexpr std::array kOutcomeCounters{
    &FastPathProfile::multicluster,
    &FastPathProfile::multinonself,
    &FastPathProfile::group_gt2,
    &FastPathProfile::self_unrelated,
    &FastPathProfile::cap_bothbig,
    &FastPathProfile::ok,
};
static_assert(kOutcomeCounters.size() == static_cast<std::size_t>(CutOutcome::Applied) + 1);

std::mutex g_profile_mutex;
FastPathProfile g_profile;

std::size_t largest_affected_cluster(const CondTreeState& st,
                                     const std::unordered_set<int>& affected) {
    std::size_t max_size = 0;
    for (int id : affected)
    {
        max_size = std::max(max_size, st.cl_members[id - st.n].size());
    }
    return max_size;
}

void record_cut(CutOutcome outcome, std::size_t cluster_size, std::size_t links) {
    if (cluster_size <= kProfileClusterSize)
    {
        return;
    }

    const std::lock_guard lock(g_profile_mutex);
    ++g_profile.hot_steps;
    const auto counter = kOutcomeCounters[static_cast<std::size_t>(outcome)];
    ++(g_profile.*counter);
    if (outcome == CutOutcome::NonSingleLink)
    {
        g_profile.nonself_edges += links;
        g_profile.cluster_sizes += cluster_size;
    }
}
#endif

bool advance_frontier(const Graph& graph,
                      std::vector<int>& frontier,
                      std::unordered_set<int>& visited) {
    std::vector<int> next;
    for (int from : frontier)
    {
        for (int edge_id : graph.incident_edges(from))
        {
            if (graph.edge_removed(edge_id))
            {
                continue;
            }

            const Edge& edge = graph.get_edges()[edge_id];
            const int to = edge.u == from ? edge.v : edge.u;
            if (visited.insert(to).second)
            {
                next.push_back(to);
            }
        }
    }
    frontier = std::move(next);
    return frontier.empty();
}

std::vector<int> find_small_side(const Graph& graph, const Edge& cut, std::size_t cap) {
    std::unordered_set<int> visited_u{cut.u}, visited_v{cut.v};
    std::vector<int> frontier_u{cut.u}, frontier_v{cut.v};
    bool u_exhausted = false, v_exhausted = false;

    while (visited_v.size() <= cap && !v_exhausted)
    {
        u_exhausted = advance_frontier(graph, frontier_u, visited_u);
        if (u_exhausted || visited_u.size() > cap)
        {
            break;
        }
        v_exhausted = advance_frontier(graph, frontier_v, visited_v);
    }

    while (!u_exhausted && visited_u.size() <= cap)
    {
        u_exhausted = advance_frontier(graph, frontier_u, visited_u);
    }

    if (!v_exhausted && visited_v.size() <= cap && visited_u.size() > cap)
    {
        while (!v_exhausted && visited_v.size() <= cap)
        {
            v_exhausted = advance_frontier(graph, frontier_v, visited_v);
        }
    }

    // An exhausted frontier added no vertices, so it remains within the cap.
    const std::unordered_set<int>* smaller = nullptr;
    if (u_exhausted && !(v_exhausted && visited_v.size() < visited_u.size()))
    {
        smaller = &visited_u;
    }
    else if (v_exhausted)
    {
        smaller = &visited_v;
    }
    if (!smaller)
    {
        return {};
    }

    std::vector<int> points(smaller->begin(), smaller->end());
    std::sort(points.begin(), points.end());  // Preserve row order across hash implementations.
    return points;
}

std::vector<int> complement_points(const std::vector<int>& points,
                                   const std::vector<int>& small_side,
                                   int size) {
    const std::unordered_set<int> small_set(small_side.begin(), small_side.end());
    std::vector<int> complement;
    complement.reserve(size);
    for (int p : points)
    {
        if (!small_set.contains(p))
        {
            complement.push_back(p);
        }
    }
    return complement;
}

bool singleton_alive(const CondTreeState& st,
                     const std::vector<int>& points,
                     const std::vector<int>& small_side) {
    const std::unordered_set<int> small_set(small_side.begin(), small_side.end());
    const auto other = std::find_if(points.begin(), points.end(), [&](int p) {
        return !small_set.contains(p);
    });
    assert(other != points.end());
    return st.self_edges[*other] > 0;
}

void apply_single_cut(CondTreeState& st, int parent, double lambda, std::vector<int> small_side) {
    const int small_size = static_cast<int>(small_side.size());
    const bool small_alive = small_size >= st.min_cluster_size &&
                             (small_size > 1 || st.self_edges[small_side.front()] > 0);

    const int parent_index = parent - st.n;
    auto& points = st.cl_members[parent_index];
    const int other_size = static_cast<int>(points.size()) - small_size;
    bool other_alive = other_size >= st.min_cluster_size;
    if (other_alive && other_size == 1)
    {
        other_alive = singleton_alive(st, points, small_side);
    }
    if (!small_alive)
    {
        for (int p : small_side)
        {
            shed_point(st, parent, p, lambda);
        }
    }

    if (other_alive)
    {
        auto other_side = complement_points(points, small_side, other_size);
        if (small_alive)
        {
            append_child_cluster(st, parent, lambda, std::move(small_side));
            append_child_cluster(st, parent, lambda, std::move(other_side));
            st.cl_members[parent_index].clear();
            st.cl_members[parent_index].shrink_to_fit();
        }
        else
        {
            points = std::move(other_side);  // Keep the continuing cluster ID.
        }
        return;
    }

    const std::unordered_set<int> small_set(small_side.begin(), small_side.end());
    for (int p : points)
    {
        if (!small_set.contains(p))
        {
            shed_point(st, parent, p, lambda);
        }
    }
    if (small_alive)
    {
        points = std::move(small_side);
    }
    else
    {
        points.clear();
        points.shrink_to_fit();
    }
}

CutOutcome handle_cut(CondTreeState& st,
                      const StepInfo& step,
                      const std::unordered_set<int>& affected,
                      const CutGroup& group) {
    if (affected.size() != 1)
    {
        return CutOutcome::Multicluster;
    }
    if (group.link_count != 1)
    {
        return CutOutcome::NonSingleLink;
    }
    if (step.j - step.i > kMaxSingleCutGroupSize)
    {
        return CutOutcome::LargeGroup;
    }
    const Edge& cut = *group.link;
    if (group.loop && group.loop->u != cut.u && group.loop->u != cut.v)
    {
        return CutOutcome::UnrelatedLoop;
    }

    const int parent = *affected.begin();
    const auto cap = static_cast<std::size_t>(st.min_cluster_size) + 1;
    auto small_side = find_small_side(st.g, cut, cap);
    // Removing a redundant edge can leave the cluster connected.
    if (small_side.empty() || small_side.size() >= st.cl_members[parent - st.n].size())
    {
        return CutOutcome::NoSplit;
    }

    apply_single_cut(st, parent, step.lambda, std::move(small_side));
    return CutOutcome::Applied;
}

}  // namespace

#ifdef MIXDEX_PROFILE_FASTPATH
FastPathProfile fast_path_profile(bool reset) {
    const std::lock_guard lock(g_profile_mutex);
    const auto snapshot = g_profile;
    if (reset)
    {
        g_profile = {};
    }
    return snapshot;
}
#endif

bool try_fast_path(CondTreeState& st,
                   const StepInfo& step,
                   const std::unordered_set<int>& affected_clusters) {
    const auto edges = std::span(st.edges).subspan(step.i, step.j - step.i);
    const auto group = classify_cut_group(edges);
#ifdef MIXDEX_PROFILE_FASTPATH
    const auto cluster_size = largest_affected_cluster(st, affected_clusters);
#endif
    const auto outcome = handle_cut(st, step, affected_clusters, group);
#ifdef MIXDEX_PROFILE_FASTPATH
    record_cut(outcome, cluster_size, group.link_count);
#endif
    return outcome == CutOutcome::Applied;
}

}  // namespace mixdex::detail
