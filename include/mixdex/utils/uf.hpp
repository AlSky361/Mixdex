/// @file uf.hpp
/// @brief Declares disjoint sets with path compression.

#pragma once
#include <cassert>
#include <cstddef>
#include <vector>

namespace mixdex {

/// @brief Maintains disjoint sets with union by size and path compression.
/// Indices must be in [0, n); Debug builds assert this precondition.
struct UF {
    /// @param n Number of singleton sets; zero is valid.
    /// @throws std::invalid_argument If n is negative.
    explicit UF(int n);

    /// @param other Source partition.
    UF(const UF& other) = default;

    /// @brief Transfers the partition and leaves the source empty.
    /// @param other Source partition.
    UF(UF&& other) noexcept;

    /// @param other Source partition.
    /// @return This partition after copying.
    UF& operator=(const UF& other);

    /// @param other Source partition.
    /// @return This partition after moving; a distinct source becomes empty.
    UF& operator=(UF&& other) noexcept;

    /// @param x Member index.
    /// @return The representative after shortening the search path.
    int find_compress(int x) noexcept;

    /// @param x Member index.
    /// @return The representative without changing parent links.
    int find_root(int x) const noexcept;

    /// @brief Updates every parent link to point directly to its representative.
    void flatten() noexcept;

    /// @param a,b Member indices.
    /// @return The merged representative, or -1 if a and b already share one.
    int unite(int a, int b) noexcept;

    /// @param a,b Member indices.
    /// @return Whether a and b share a representative; may compress paths.
    bool same(int a, int b) noexcept {
        return find_compress(a) == find_compress(b);
    }

    /// @return Current number of components.
    int n_comp() const noexcept {
        return n_comp_;
    }

protected:
    /// @param x Member index checked in Debug builds.
    void assert_index([[maybe_unused]] int x) const noexcept {
        assert(x >= 0 && static_cast<std::size_t>(x) < parent_.size());
    }

    std::vector<int> parent_;  ///< A representative is its own parent.
    std::vector<int> size_;    ///< Component sizes stored at representatives.
    int n_comp_{0};            ///< Count of current representatives.

private:
    void swap_storage(UF& other) noexcept;
};

}  // namespace mixdex
