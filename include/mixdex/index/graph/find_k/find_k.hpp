/// @file find_k.hpp
/// @brief Declares neighbor-count selection for approximate MST construction.

#pragma once
#include <optional>
#include <utility>
#include <vector>

namespace mixdex {

/// Each row has a list of index-distance pairs in nondecreasing distance order.
using KnnLists = std::vector<std::vector<std::pair<int, double>>>;

/// @param lists Sorted lists indexed by source row.
/// @param m_pts Minimum prefix length to consider.
/// @return The least prefix length yielding connectivity, or -1 if none does.
inline int min_connected_k(const KnnLists& lists, int m_pts);

/// @param search Neighbor search supporting batched stored queries.
/// @param m_pts Positive lower search bound.
/// @param k_max Upper search bound, at most the indexed row count.
/// @return The least connected k in the interval, or -1 on failure.
template <typename Search>
int find_k_connected(const Search& search, int m_pts, int k_max);

/// @brief Reports a connected neighbor count and its search data.
struct AutoK {
    int k_star;      ///< Smallest connected prefix length.
    int k_opt;       ///< min(k_max, ceil(margin * k_star)).
    KnnLists lists;  ///< Cached lists from a query of at least k_opt neighbors.
};

/// @brief Chooses the approximate MST neighbor count and reuses computed lists.
/// @param search Neighbor search supporting batched stored queries.
/// @param m_pts Positive lower search bound.
/// @param k_max Upper search bound, at most the indexed row count.
/// @param margin Finite factor of at least one applied to the smallest connected count.
/// @return Selected count and cached lists, or nullopt if no connected count is found.
template <typename Search>
std::optional<AutoK> auto_select_k(const Search& search, int m_pts, int k_max, double margin);

}  // namespace mixdex

#include "find_k.ipp"
