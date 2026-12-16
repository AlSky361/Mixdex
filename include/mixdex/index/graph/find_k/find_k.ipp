/// @file find_k.ipp
/// @brief Selects a neighbor count for graph connectivity.

#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>

#include "mixdex/index/graph/find_k/find_k.hpp"
#include "mixdex/index/graph/knn_graph/knn_graph.hpp"
#include "mixdex/utils/aliases.hpp"
#include "mixdex/utils/graph.hpp"
#include "mixdex/utils/uf.hpp"

namespace mixdex {

inline int min_connected_k(const KnnLists& lists, int m_pts) {
    const int n = static_cast<int>(lists.size());
    if (n == 0 || m_pts <= 0)
    {
        return -1;
    }

    std::size_t k_layers = 0;
    for (const auto& l : lists)
    {
        k_layers = std::max(k_layers, l.size());
    }

    UF uf(n);
    for (std::size_t k = 0; k < k_layers; ++k)
    {
        for (Idx i = 0; i < n; ++i)
        {
            if (k < lists[i].size())
            {
                uf.unite(i, lists[i][k].first);
            }
        }

        if (static_cast<int>(k) + 1 >= m_pts && uf.n_comp() == 1)
        {
            return static_cast<int>(k) + 1;
        }
    }
    return -1;
}

namespace detail {

/// @param k,limit Current prefix length and its upper bound.
/// @return The doubled length capped before multiplication can overflow.
inline int grow_prefix(int k, int limit) {
    return k > limit / 2 ? limit : 2 * k;
}

/// @param search Batch search with consistent neighbor ordering across prefix lengths.
/// @param m_pts,k_max Inclusive range of eligible prefix lengths.
/// @param first Initial batch width in that range for valid inputs.
/// @param margin Finite expansion factor of at least one.
/// @return The first connected prefix and cached neighbors, or nullopt on failure.
template <typename Search>
std::optional<AutoK> connected_prefix(
    const Search& search, int m_pts, int k_max, int first, double margin) {
    if (m_pts <= 0 || k_max < m_pts || k_max > search.n_rows())
    {
        return std::nullopt;
    }
    for (int k = first;; k = grow_prefix(k, k_max))
    {
        auto lists = search.knn_batch(k);
        const int k_star = min_connected_k(lists, m_pts);
        if (k_star >= 0)
        {
            const int k_opt =
                static_cast<int>(std::min(static_cast<double>(k_max), std::ceil(margin * k_star)));
            if (k_opt > k)
            {
                lists = search.knn_batch(k_opt);
            }
            return AutoK{k_star, k_opt, std::move(lists)};
        }
        if (k == k_max)
        {
            return std::nullopt;
        }
    }
}

}  // namespace detail

template <typename Search>
int find_k_connected(const Search& search, int m_pts, int k_max) {
    const auto selected = detail::connected_prefix(search, m_pts, k_max, m_pts, 1.0);
    return selected ? selected->k_star : -1;
}

template <typename Search>
std::optional<AutoK> auto_select_k(const Search& search, int m_pts, int k_max, double margin) {
    if (m_pts <= 0 || !std::isfinite(margin) || margin < 1.0)
    {
        return std::nullopt;
    }
    return detail::connected_prefix(
        search, m_pts, k_max, detail::grow_prefix(m_pts, k_max), margin);
}

}  // namespace mixdex
