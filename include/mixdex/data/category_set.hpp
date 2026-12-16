/// @file category_set.hpp
/// @brief Declares a view of sorted category codes.

#pragma once

#include <algorithm>
#include <cstddef>
#include <span>

namespace mixdex {

/// Non-owning category view; input codes must be sorted.
class CategorySet {
public:
    constexpr CategorySet() noexcept = default;

    /// @param cats Sorted codes; storage must outlive the view.
    constexpr explicit CategorySet(std::span<const int> cats) noexcept : categories_(cats) {
    }

    /// @param c Category code to look up.
    /// @return Whether the code is present.
    constexpr bool contains(int c) const noexcept {
        return std::binary_search(categories_.begin(), categories_.end(), c);
    }

    /// @param other Sorted category view to compare.
    /// @return Whether the views share a code.
    bool intersects(const CategorySet& other) const noexcept;

    /// @return Iterator over the borrowed codes in sorted order.
    auto begin() const noexcept {
        return categories_.begin();
    }

    /// @return Past-the-end iterator for the borrowed codes.
    auto end() const noexcept {
        return categories_.end();
    }

    /// @return Number of entries in the sorted view.
    std::size_t size() const noexcept {
        return categories_.size();
    }

private:
    std::span<const int> categories_;
};

}  // namespace mixdex
