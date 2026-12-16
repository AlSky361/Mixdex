/// @file node_categories.cpp

#include "mixdex/index/ball_tree/node_categories.hpp"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <limits>
#include <span>
#include <stdexcept>

#include "mixdex/data/dataset.hpp"
#include "mixdex/utils/aliases.hpp"
#include "mixdex/utils/exceptions.hpp"

namespace mixdex {

namespace {

void append_dense_codes(StridedSpan<Code> column,
                        std::span<const int> rows,
                        std::size_t code_range,
                        std::vector<unsigned char>& seen,
                        std::vector<Code>& categories) {
    seen.assign(code_range, 0);
    for (Idx row : rows)
    {
        seen[column[row]] = 1;
    }
    for (Code code = 0; code < static_cast<Code>(code_range); ++code)
    {
        if (seen[code])
        {
            categories.push_back(code);
        }
    }
}

void append_sparse_codes(StridedSpan<Code> column,
                         std::span<const int> rows,
                         std::vector<Code>& categories) {
    const auto start = categories.size();
    for (Idx row : rows)
    {
        categories.push_back(column[row]);
    }
    const auto first = categories.begin() + static_cast<std::ptrdiff_t>(start);
    std::sort(first, categories.end());
    categories.erase(std::unique(first, categories.end()), categories.end());
}

NodeCatPresent::SizeRange summarize_sets(StridedSpan<Code> column,
                                         std::span<const int> rows,
                                         const std::vector<std::vector<Code>>& dictionary) {
    using SizeRange = NodeCatPresent::SizeRange;
    SizeRange range{std::numeric_limits<std::size_t>::max(), 0};
    for (Idx row : rows)
    {
        const auto& members = dictionary[column[row]];
        if (range.possible != SizeRange::kUnrestricted)
        {
            range.possible |= SizeRange::member_mask(members);
        }
        range.low = std::min(range.low, members.size());
        range.high = std::max(range.high, members.size());
    }
    return range;
}

}  // namespace

void NodeCatPresent::build(const Dataset& data, const std::vector<int>& idx, Idx low, Idx high) {
    build(data, idx, low, high, true);
}

void NodeCatPresent::build(
    const Dataset& data, const std::vector<int>& idx, Idx low, Idx high, bool keep_set_codes) {
    if (low < 0 || high < 0 || static_cast<std::size_t>(high) > idx.size() || low > high)
    {
        mixdex::detail::fail<std::invalid_argument>("NodeCatPresent::build: invalid index range");
    }

    const int n_cat = static_cast<int>(data.n_cat());
    offsets_.assign(static_cast<std::size_t>(n_cat) + 1, 0);
    categories_.clear();
    set_sizes_.clear();
    set_sizes_.reserve(data.category_sets().size());

    const auto rows =
        std::span(idx).subspan(static_cast<std::size_t>(low), static_cast<std::size_t>(high - low));
    std::size_t max_categories = 0;
    for (Idx k = 0; k < n_cat; ++k)
    {
        if (keep_set_codes || !data.category_sets().contains(k))
        {
            max_categories += std::min(rows.size(), data.categories_size(k));
        }
    }
    categories_.reserve(max_categories);

    std::vector<unsigned char> seen;
    for (Idx k = 0; k < n_cat; ++k)
    {
        const auto col = data.col_cat_span(k);
        const auto it = data.category_sets().find(k);
        if (it != data.category_sets().end())
        {
            set_sizes_.push_back(summarize_sets(col, rows, it->second));
            if (!keep_set_codes)
            {
                offsets_[k + 1] = categories_.size();
                continue;
            }
        }
        const auto code_range = data.categories_size(k);
        // A byte per code fits in the space of the observed codes in this case.
        if ((code_range + sizeof(Code) - 1) / sizeof(Code) <= rows.size())
        {
            append_dense_codes(col, rows, code_range, seen, categories_);
        }
        else
        {
            append_sparse_codes(col, rows, categories_);
        }
        offsets_[k + 1] = categories_.size();
    }
}

NodeCatPresent NodeCatPresent::merge(const NodeCatPresent& a, const NodeCatPresent& b) {
    NodeCatPresent result;
    const int n_cat = a.n_features();
    result.offsets_.assign(static_cast<std::size_t>(n_cat) + 1, 0);
    result.categories_.reserve(a.categories_.size() + b.categories_.size());

    for (Idx k = 0; k < n_cat; ++k)
    {
        CategorySet ca = a[k];
        CategorySet cb = b[k];
        std::set_union(
            ca.begin(), ca.end(), cb.begin(), cb.end(), std::back_inserter(result.categories_));
        result.offsets_[k + 1] = result.categories_.size();
    }
    result.set_sizes_.reserve(a.set_sizes_.size());
    for (std::size_t i = 0; i < a.set_sizes_.size(); ++i)
    {
        const auto x = a.set_sizes_[i], y = b.set_sizes_[i];
        result.set_sizes_.push_back(
            {std::min(x.low, y.low), std::max(x.high, y.high), x.possible | y.possible});
    }
    return result;
}

}  // namespace mixdex
