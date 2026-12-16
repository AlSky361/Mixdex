/// @file brute_force.ipp
/// @brief Implements exhaustive neighbor and radius searches.

#pragma once
#include <vector>

#include "mixdex/index/brute_force/brute_force.hpp"
#include "mixdex/utils/aliases.hpp"

namespace mixdex {

template <typename Metric>
template <class Visit>
void BruteForceSearch<Metric>::visit_rows(int excluded, Visit visit) const {
    const int n = data.n_rows();
    for (Idx i = 0; i < n; ++i)
    {
        if (i != excluded)
        {
            visit(i);
        }
    }
}

template <typename Metric>
std::vector<std::pair<int, double>> BruteForceSearch<Metric>::knn(Idx query_idx, int k) const {
    check_k(k);
    check_query_index(query_idx);
    FixedMaxHeap heap(heap_capacity(k));
    visit_rows(query_idx, [&](Idx i) {
        heap.try_insert(dist(query_idx, i), i);
    });
    return heap.sorted();
}

template <typename Metric>
std::vector<std::pair<int, double>> BruteForceSearch<Metric>::radius_query(Idx query_idx,
                                                                           double r) const {
    check_radius(r);
    check_query_index(query_idx);
    std::vector<std::pair<int, double>> result;
    visit_rows(query_idx, [&](Idx i) {
        const double d = dist(query_idx, i);
        if (d <= r)
        {
            result.emplace_back(i, d);
        }
    });

    sort_neighbours(result);
    return result;
}

template <typename Metric>
std::vector<std::pair<int, double>> BruteForceSearch<Metric>::knn(const RowView& q, int k) const {
    check_row(q);
    check_external_ready();
    check_k(k);
    FixedMaxHeap heap(heap_capacity(k));
    visit_rows(kInvalidIdx, [&](Idx i) {
        heap.try_insert(distance(data, q, i), i);
    });
    return heap.sorted();
}

template <typename Metric>
std::vector<std::pair<int, double>> BruteForceSearch<Metric>::radius_query(const RowView& q,
                                                                           double r) const {
    check_row(q);
    check_external_ready();
    check_radius(r);
    std::vector<std::pair<int, double>> result;
    visit_rows(kInvalidIdx, [&](Idx i) {
        const double d = distance(data, q, i);
        if (d <= r)
        {
            result.emplace_back(i, d);
        }
    });
    sort_neighbours(result);
    return result;
}

}  // namespace mixdex
