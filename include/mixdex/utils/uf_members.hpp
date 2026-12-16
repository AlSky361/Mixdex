/// @file uf_members.hpp
/// @brief Declares disjoint sets with component member lists.

#pragma once
#include <vector>

#include "mixdex/utils/uf.hpp"

namespace mixdex {

/// @brief Maintains disjoint sets and their member lists.
struct UFMembers : private UF {
    /// @param n Nonnegative number of singleton member lists.
    /// @throws std::invalid_argument If n is negative.
    explicit UFMembers(int n);

    /// @param other Source partition and member lists.
    UFMembers(const UFMembers& other) = default;

    /// @brief Transfers the partition and member lists and leaves the source empty.
    /// @param other Source partition and member lists.
    UFMembers(UFMembers&& other) noexcept;

    /// @param other Source partition and member lists.
    /// @return This partition after copying.
    UFMembers& operator=(const UFMembers& other);

    /// @param other Source partition and member lists.
    /// @return This partition after moving; a distinct source becomes empty.
    UFMembers& operator=(UFMembers&& other) noexcept;

    using UF::find_compress;
    using UF::find_root;
    using UF::flatten;
    using UF::n_comp;
    using UF::same;

    /// @brief Joins the components containing two members.
    /// @param a,b Valid member indices, which may already share a component.
    /// @return The representative after the union.
    int unite(int a, int b);

    /// @param x Valid member index.
    /// @return Number of members in its component.
    int size_of(int x) noexcept;

    /// @param x Valid member index.
    /// @return The component member list; a subsequent union can change it.
    const std::vector<int>& members_of(int x) noexcept;

private:
    std::vector<std::vector<int>> members_;
};

}  // namespace mixdex
