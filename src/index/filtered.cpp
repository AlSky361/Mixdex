/// @file filtered.cpp

#include <algorithm>
#include <stdexcept>

#include "mixdex/distance.hpp"
#include "mixdex/index/ball_tree/ball_tree.hpp"
#include "mixdex/index/neighbours.hpp"
#include "mixdex/utils/aliases.hpp"
#include "mixdex/utils/exceptions.hpp"
#include "mixdex/utils/fm_heap.hpp"

namespace mixdex {

void NeighbourSearch::check_filtered_query(const RowView& q,
                                           int k,
                                           std::span<const unsigned char> active,
                                           std::span<const int> excluded) const {
    check_k(k);
    check_row(q);
    check_external_ready();
    const int n = n_rows();
    if (active.size() != static_cast<std::size_t>(n))
    {
        mixdex::detail::fail<std::invalid_argument>("active mask size does not match dataset");
    }
    if (!std::is_sorted(excluded.begin(), excluded.end()))
    {
        mixdex::detail::fail<std::invalid_argument>("excluded rows must be sorted");
    }
    for (Idx i : excluded)
    {
        if (i < 0 || i >= n)
        {
            mixdex::detail::fail<std::invalid_argument>("excluded row out of range");
        }
    }
}

namespace {

bool eligible(Idx i, std::span<const unsigned char> active, std::span<const int> excluded) {
    return active[i] && !std::binary_search(excluded.begin(), excluded.end(), i);
}

}  // namespace

std::vector<std::pair<int, double>> NeighbourSearch::knn_filtered(
    const RowView& q,
    int k,
    std::span<const unsigned char> active,
    std::span<const int> excluded) const {
    check_filtered_query(q, k, active, excluded);
    FixedMaxHeap heap(heap_capacity(k));
    for (Idx i = 0; i < n_rows(); ++i)
    {
        if (eligible(i, active, excluded))
        {
            heap.try_insert(distance(dataset(), q, i), i);
        }
    }
    return heap.sorted();
}

std::vector<std::pair<int, double>> BallTree::knn_filtered(const RowView& q,
                                                           int k,
                                                           std::span<const unsigned char> active,
                                                           std::span<const int> excluded) const {
    check_filtered_query(q, k, active, excluded);
    if (root() < 0)
    {
        return {};
    }
    FixedMaxHeap heap(heap_capacity(k));
    std::vector<std::pair<int, double>> stack{{root(), lower_bound_row(q, root())}};
    while (!stack.empty())
    {
        const auto [v, bound] = stack.back();
        stack.pop_back();
        if (heap.full() && bound > heap.max_distance())
        {
            continue;
        }
        const auto& node = nodes()[v];
        if (!node.is_leaf())
        {
            const auto left = std::pair{node.left, lower_bound_row(q, node.left)};
            const auto right = std::pair{node.right, lower_bound_row(q, node.right)};
            const bool left_first = left.second <= right.second;
            stack.push_back(left_first ? right : left);
            stack.push_back(left_first ? left : right);
            continue;
        }

        for (int pos = node.low; pos < node.high; ++pos)
        {
            const Idx i = indices()[pos];
            if (!eligible(i, active, excluded))
            {
                continue;
            }
            heap.try_insert(distance_bounded(dataset(), q, i, heap.max_distance()), i);
        }
    }
    return heap.sorted();
}

}  // namespace mixdex
