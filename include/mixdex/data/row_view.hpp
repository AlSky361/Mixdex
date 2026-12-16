/// @file row_view.hpp
/// @brief Declares the borrowed coordinates of one row.

#pragma once

#include <span>
#include <vector>

#include "mixdex/utils/aliases.hpp"

namespace mixdex {

/// Non-owning row view with separate numeric and categorical blocks.
struct RowView {
    std::span<const double> num;  ///< Numeric coordinates in numeric feature order.
    std::span<const Code> cat;    ///< Codes in categorical feature order.
    std::span<const std::vector<Code>>
        cat_sets{};  ///< Optional query member sets in categorical column order.
};

}  // namespace mixdex
