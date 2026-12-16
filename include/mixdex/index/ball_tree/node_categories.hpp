/// @file node_categories.hpp
/// @brief Declares per-node categorical summaries.

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "mixdex/data/category_set.hpp"
#include "mixdex/utils/aliases.hpp"

namespace mixdex {

class Dataset;

/// @brief Stores sorted category codes in one buffer with per-feature offsets.
class NodeCatPresent {
public:
    /// @brief Collects the distinct codes present per categorical feature.
    /// @param data Dataset containing the selected rows.
    /// @param idx Dataset row indices in node order.
    /// @param low,high Half-open range in idx.
    /// @throws std::invalid_argument If [low, high) is not a valid range in idx.
    void build(const Dataset& data, const std::vector<int>& idx, Idx low, Idx high);

    /// @param a,b Summaries with the same categorical feature layout.
    /// @return The union of the two code sets for each feature.
    static NodeCatPresent merge(const NodeCatPresent& a, const NodeCatPresent& b);

    /// @param k Valid categorical feature index.
    /// @return Borrowed codes, empty for set columns in search-only trees.
    CategorySet operator[](Idx k) const noexcept {
        return CategorySet(
            std::span<const int>(categories_).subspan(offsets_[k], offsets_[k + 1] - offsets_[k]));
    }

    /// Cardinalities and possible members of a set column in this node.
    struct SizeRange {
        std::size_t low;   ///< Smallest set size.
        std::size_t high;  ///< Largest set size.

        /// Disables the intersection limit when some codes fall outside the mask.
        static constexpr auto kUnrestricted = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t possible{};  ///< Union of member bits or kUnrestricted.

        /// @param members Canonical member codes, sorted in increasing order.
        /// @return Union mask or kUnrestricted if any code exceeds the mask width.
        static std::uint64_t member_mask(std::span<const Code> members) noexcept {
            constexpr auto kWidth = std::numeric_limits<std::uint64_t>::digits;
            if (members.size() > kWidth)
            {
                return kUnrestricted;
            }
            std::uint64_t mask = 0;
            for (Code code : members)
            {
                if (code < 0 || code >= kWidth)
                {
                    return kUnrestricted;
                }
                mask |= std::uint64_t{1} << code;
            }
            return mask;
        }
    };

    /// @return Cardinality intervals in set-column order, excluding scalar columns.
    std::span<const SizeRange> set_sizes() const noexcept {
        return set_sizes_;
    }

    /// @return Number of categorical features represented by the summary.
    int n_features() const noexcept {
        return offsets_.empty() ? 0 : static_cast<int>(offsets_.size() - 1);
    }

    /// @return Whether the summary represents zero features.
    bool empty() const noexcept {
        return n_features() == 0;
    }

private:
    friend class BallTree;

    void build(
        const Dataset& data, const std::vector<int>& idx, Idx low, Idx high, bool keep_set_codes);

    std::vector<SizeRange> set_sizes_;
    std::vector<int> categories_;
    std::vector<std::size_t> offsets_;
};

}  // namespace mixdex
