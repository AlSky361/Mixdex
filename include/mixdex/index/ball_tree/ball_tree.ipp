/// @file ball_tree.ipp
/// @brief Implements BallTree traversal and queries.

#pragma once
#include <atomic>
#include <cstdlib>

#include "mixdex/density/mreach/mreach.hpp"
#include "mixdex/distance.hpp"
#include "mixdex/index/ball_tree/ball_tree.hpp"
#include "mixdex/utils/aliases.hpp"
#include "mixdex/utils/checked_arithmetic.hpp"

namespace mixdex {

/// Visits accumulated across threads while kNN profiling is active.
inline std::atomic<Count> g_knn_nodes_visited{0};

/// @return Whether MIXDEX_PROFILE_KNN was set on first use.
inline bool knn_profile_enabled() {
    static bool enabled = std::getenv("MIXDEX_PROFILE_KNN") != nullptr;
    return enabled;
}

inline double BallTree::call_metric(Idx i, Idx j) const {
    const auto distance = [this](int a, int b) {
        return mixdex::distance(data_, a, b);
    };
    if (metric_type_ == MetricType::MReach)
    {
        return mreach_distance(*core_dist(), i, j, distance);
    }
    return distance(i, j);
}

inline double BallTree::dist_to(const RowView& q, Idx query_idx, Idx j, double bound) const {
    if (metric_type_ == MetricType::MReach)
    {
        const auto distance = [this, &q, bound](int, int b) {
            return distance_bounded(data_, q, b, bound);
        };
        return mreach_distance(*core_dist(), query_idx, j, distance);
    }
    return distance_bounded(data_, q, j, bound);
}

inline void BallTree::knn_search(Idx node_idx,
                                 const RowView& q,
                                 Idx query_idx,
                                 FixedMaxHeap& heap) const {
    if (node_idx == kInvalidIdx)
    {
        return;
    }

    struct StackEntry {
        Idx node_idx;
        bool deferred;
        double lower_bound;
    };

    thread_local std::vector<StackEntry> stack;
    stack.clear();
    stack.push_back({node_idx, false, lb_node(q, query_idx, node_idx)});

    while (!stack.empty())
    {
        StackEntry entry = stack.back();
        stack.pop_back();

        const bool pruned = heap.full() && entry.lower_bound > heap.max_distance();
        if (entry.deferred && pruned)
        {
            continue;
        }

        if (knn_profile_enabled())
        {
            detail::increment_count(g_knn_nodes_visited);
        }

        if (pruned)
        {
            continue;
        }

        const Node& node = nodes()[entry.node_idx];
        if (!node.is_leaf())
        {
            const auto left = knn_bounds(q, query_idx, node.left);
            const auto right = knn_bounds(q, query_idx, node.right);
            const bool left_first = left.order <= right.order;
            stack.push_back(
                {left_first ? node.right : node.left, true, left_first ? right.prune : left.prune});
            stack.push_back(
                {left_first ? node.left : node.right,
                 false,
                 left_first ? left.prune : right.prune});
            continue;
        }

        for (Idx i = node.low; i < node.high; ++i)
        {
            const Idx idx = indices()[i];
            if (idx == query_idx)
            {
                continue;
            }
            heap.try_insert(dist_to(q, query_idx, idx, heap.max_distance()), idx);
        }
    }
}

template <class Sink>
inline void BallTree::radius_traverse(
    Idx node_idx, const RowView& q, Idx query_idx, double r, Sink&& sink) const {
    if (node_idx == kInvalidIdx)
    {
        return;
    }
    thread_local std::vector<int> stack;
    stack.clear();
    stack.push_back(node_idx);

    while (!stack.empty())
    {
        Idx ni = stack.back();
        stack.pop_back();

        const Node& node = nodes()[ni];

        double lb = lb_node(q, query_idx, ni);
        if (lb > r)
        {
            continue;
        }

        if (!node.is_leaf())
        {
            stack.push_back(node.left);
            stack.push_back(node.right);
            continue;
        }

        for (Idx i = node.low; i < node.high; ++i)
        {
            const Idx idx = indices()[i];
            if (idx == query_idx)
            {
                continue;
            }
            const double d = dist_to(q, query_idx, idx, r);
            if (d <= r && !sink(idx, d))
            {
                return;
            }
        }
    }
}

inline void BallTree::radius_search(Idx node_idx,
                                    const RowView& q,
                                    Idx query_idx,
                                    double r,
                                    std::vector<std::pair<int, double>>& result) const {
    radius_traverse(node_idx, q, query_idx, r, [&result](Idx idx, double d) {
        result.emplace_back(idx, d);
        return true;
    });
}

namespace detail {
/// @param k Maximum number of entries for this search.
/// @return The current thread's heap, cleared for reuse.
inline FixedMaxHeap& thread_heap(int k) {
    thread_local FixedMaxHeap heap(0);
    heap.reset(static_cast<std::size_t>(k));
    return heap;
}
}  // namespace detail

inline std::vector<std::pair<int, double>> BallTree::knn(Idx query_idx, int k) const {
    check_k(k);
    check_query_index(query_idx);
    FixedMaxHeap& heap = detail::thread_heap(heap_capacity(k));
    knn_search(root(), data_.row(query_idx), query_idx, heap);
    return heap.sorted();
}

inline double BallTree::kth_distance(Idx query_idx, int k) const {
    check_k(k);
    check_query_index(query_idx);
    FixedMaxHeap& heap = detail::thread_heap(heap_capacity(k));
    knn_search(root(), data_.row(query_idx), query_idx, heap);
    return heap.farthest();
}

inline bool BallTree::has_neighbours_within(Idx query_idx, double r, int at_least) const {
    check_radius(r);
    check_query_index(query_idx);
    if (at_least <= 0)
    {
        return true;
    }
    int count = 0;
    radius_traverse(root(), data_.row(query_idx), query_idx, r, [&count, at_least](int, double) {
        return ++count < at_least;
    });
    return count >= at_least;
}

inline void BallTree::radius_ids(Idx query_idx, double r, std::vector<int>& out) const {
    check_radius(r);
    check_query_index(query_idx);
    out.clear();
    radius_traverse(root(), data_.row(query_idx), query_idx, r, [&out](Idx idx, double) {
        out.push_back(idx);
        return true;
    });
}

inline std::vector<std::pair<int, double>> BallTree::radius_query(Idx query_idx, double r) const {
    check_radius(r);
    check_query_index(query_idx);
    std::vector<std::pair<int, double>> result;
    radius_search(root(), data_.row(query_idx), query_idx, r, result);
    sort_neighbours(result);
    return result;
}

inline std::vector<std::pair<int, double>> BallTree::knn(const RowView& q, int k) const {
    check_row(q);
    check_external_ready();
    check_k(k);
    FixedMaxHeap& heap = detail::thread_heap(heap_capacity(k));
    knn_search(root(), q, -1, heap);
    return heap.sorted();
}

inline double BallTree::kth_distance(const RowView& q, int k) const {
    check_row(q);
    check_external_ready();
    check_k(k);
    FixedMaxHeap& heap = detail::thread_heap(heap_capacity(k));
    knn_search(root(), q, -1, heap);
    return heap.farthest();
}

inline std::vector<std::pair<int, double>> BallTree::radius_query(const RowView& q,
                                                                  double r) const {
    check_row(q);
    check_external_ready();
    check_radius(r);
    std::vector<std::pair<int, double>> result;
    radius_search(root(), q, -1, r, result);
    sort_neighbours(result);
    return result;
}

}  // namespace mixdex
