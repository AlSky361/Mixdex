/// @file ball_tree.cpp

// Method references: docs/references.md#spanning-trees-and-dual-tree-search
#include "mixdex/index/ball_tree/ball_tree.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <utility>

#include "mixdex/density/mreach/mreach.hpp"
#include "mixdex/distance.hpp"
#include "mixdex/utils/aliases.hpp"
#include "mixdex/utils/checked_arithmetic.hpp"
#include "mixdex/utils/constants.hpp"
#include "mixdex/utils/exceptions.hpp"

using namespace mixdex::constants;

namespace mixdex {
namespace {

// Compare weighted pair sums without materializing their common denominator.
using SplitScore = std::pair<int, double>;

SplitScore split_score(double sum, double weight, int shift = 0) {
    if (sum == 0.0)
    {
        return {std::numeric_limits<int>::lowest(), 0.0};
    }
    int sum_exp, weight_exp, product_exp;
    const double product = std::frexp(sum, &sum_exp) * std::frexp(weight, &weight_exp);
    const double fraction = std::frexp(product, &product_exp);
    return {sum_exp + weight_exp + product_exp + shift, fraction};
}

SplitScore numeric_split_score(std::span<double> values, double weight) {
    std::sort(values.begin(), values.end());
    const auto n = values.size();
    const double magnitude = std::max(std::abs(values.front()), std::abs(values.back()));
    int shift = 0;
    // Leave room for opposite signs and the sum of all pair differences.
    if (magnitude >
        std::numeric_limits<double>::max() / static_cast<double>(n) / static_cast<double>(n))
    {
        std::frexp(magnitude, &shift);
        for (auto& value : values)
        {
            value = std::scalbn(value, -shift);
        }
    }

    double sum = 0.0;
    for (std::size_t i = 0; i < n / 2; ++i)
    {
        const auto last = n - 1 - i;
        sum += static_cast<double>(last - i) * (values[last] - values[i]);
    }
    return split_score(sum, weight, shift);
}

bool best_num_axis_scored(const Dataset& data,
                          const std::vector<int>& idx,
                          Idx low,
                          Idx high,
                          int* out_axis,
                          SplitScore* out_score) {
    const int n_num = data.n_num();
    if (n_num == 0)
    {
        return false;
    }
    const int n = high - low;

    int best_axis = 0;
    SplitScore best_score = split_score(0.0, 1.0);

    std::vector<double> vals(n);

    for (Idx k = 0; k < n_num; ++k)
    {
        auto col = data.col_num_span(k);

        for (Idx i = 0; i < n; ++i)
        {
            vals[i] = col[idx[low + i]];
        }
        const auto score = numeric_split_score(vals, data.weight(k));

        if (score > best_score)
        {
            best_score = score;
            best_axis = k;
        }
    }

    *out_axis = best_axis;
    *out_score = best_score;
    return true;
}

constexpr std::size_t kSmallCodeRange = 32;

struct CategoryStats {
    Count equal_pairs{0};
    Code mode{0};
    int max_count{0};

    void add(Code code, int count) noexcept {
        if (count == 0)
        {
            return;
        }
        const Count frequency = static_cast<Count>(count);
        equal_pairs += frequency * (frequency - 1) / 2;
        if (count > max_count || (count == max_count && code < mode))
        {
            max_count = count;
            mode = code;
        }
    }
};

template <class Counts>
void count_categories(StridedSpan<Code> column, std::span<const int> rows, Counts& counts) {
    for (Idx row : rows)
    {
        ++counts[column[row]];
    }
}

class CategoryHistogram {
public:
    CategoryStats summarize(StridedSpan<Code> column,
                            std::span<const int> rows,
                            std::size_t code_range) {
        if (rows.size() == 1)
        {
            return {0, column[rows.front()], 1};
        }
        CategoryStats stats;
        if (code_range <= std::max(rows.size(), kSmallCodeRange))
        {
            dense_.assign(code_range, 0);
            count_categories(column, rows, dense_);
            for (std::size_t i = 0; i < dense_.size(); ++i)
            {
                stats.add(static_cast<Code>(i), dense_[i]);
            }
        }
        else
        {
            sparse_.clear();
            sparse_.reserve(rows.size());
            count_categories(column, rows, sparse_);
            for (const auto& [code, count] : sparse_)
            {
                stats.add(code, count);
            }
        }
        return stats;
    }

private:
    std::vector<int> dense_;
    std::unordered_map<Code, int> sparse_;
};

bool best_cat_axis_scored(const Dataset& data,
                          const std::vector<int>& idx,
                          Idx low,
                          Idx high,
                          int* out_axis,
                          SplitScore* out_score) {
    const int n_cat = data.n_cat();
    if (n_cat == 0)
    {
        return false;
    }
    const auto rows = std::span<const int>(idx).subspan(low, high - low);
    const Count n = rows.size();
    const Count pair_count = n * (n - 1) / 2;
    const int n_num = data.n_num();

    int best_axis = 0;
    SplitScore best_score = split_score(0.0, 1.0);
    CategoryHistogram histogram;

    for (Idx k = 0; k < n_cat; ++k)
    {
        const auto stats = histogram.summarize(data.col_cat_span(k), rows, data.categories_size(k));
        const Count unequal_pairs = pair_count - stats.equal_pairs;
        const auto score = split_score(static_cast<double>(unequal_pairs), data.weight(n_num + k));

        if (score > best_score)
        {
            best_score = score;
            best_axis = k;
        }
    }

    *out_axis = best_axis;
    *out_score = best_score;
    return true;
}

void fill_bbox(const Dataset& data,
               const std::vector<int>& idx,
               std::span<double> node_lo,
               std::span<double> node_hi,
               Idx low,
               Idx high) {
    const int n_num = data.n_num();

    for (Idx k = 0; k < n_num; ++k)
    {
        auto col = data.col_num_span(k);
        double mn = col[idx[low]];
        double mx = mn;
        for (Idx i = low + 1; i < high; ++i)
        {
            double v = col[idx[i]];
            if (v < mn)
            {
                mn = v;
            }
            if (v > mx)
            {
                mx = v;
            }
        }
        node_lo[k] = mn;
        node_hi[k] = mx;
    }
}

int find_center(const Dataset& data, const std::vector<int>& idx, Idx low, Idx high) {
    const int n_num = data.n_num();
    const int n_cat = data.n_cat();

    const int n = high - low;

    std::vector<double> mean(n_num, 0.0);
    for (Idx i = low; i < high; ++i)
    {
        auto row = data.row_num_span(idx[i]);
        for (Idx k = 0; k < n_num; ++k)
        {
            mean[k] += row[k];
        }
    }
    for (double& v : mean)
    {
        v /= n;
    }

    std::vector<Code> mode(n_cat);
    CategoryHistogram histogram;
    const auto rows = std::span<const int>(idx).subspan(low, n);
    for (Idx k = 0; k < n_cat; ++k)
    {
        mode[k] = histogram.summarize(data.col_cat_span(k), rows, data.categories_size(k)).mode;
    }

    Idx best_pt = idx[low];
    double best_dist = kInf;

    for (Idx i = low; i < high; ++i)
    {
        auto row = data.row_num_span(idx[i]);
        double d = 0.0;

        for (Idx k = 0; k < n_num; ++k)
        {
            d += data.weight(k) * std::abs(row[k] - mean[k]);
        }

        auto oth = data.row_cat_span(idx[i]);
        for (Idx k = 0; k < n_cat; ++k)
        {
            if (oth[k] != mode[k])
            {
                d += data.weight(n_num + k);
            }
        }

        if (d < best_dist)
        {
            best_dist = d;
            best_pt = idx[i];
        }
    }

    return best_pt;
}

void merge_bbox(std::span<double> parent_lo,
                std::span<double> parent_hi,
                std::span<const double> left_lo,
                std::span<const double> left_hi,
                std::span<const double> right_lo,
                std::span<const double> right_hi) {
    const int n_num = static_cast<int>(left_lo.size());
    for (Idx k = 0; k < n_num; ++k)
    {
        parent_lo[k] = std::min(left_lo[k], right_lo[k]);
        parent_hi[k] = std::max(left_hi[k], right_hi[k]);
    }
}

void merge_cat_present(BallTree::Node& parent,
                       const BallTree::Node& left,
                       const BallTree::Node& right) {
    parent.cat_present = NodeCatPresent::merge(left.cat_present, right.cat_present);
}

}  // namespace

int BallTree::build(Idx low, Idx high, std::vector<int>& scratch) {
    const Idx ni =
        detail::checked_index_size(nodes_.size() + 1, "BallTree: node count exceeds int capacity") -
        1;
    nodes_.push_back(Node{});
    nodes_[ni].low = low;
    nodes_[ni].high = high;

    const int n_num = static_cast<int>(data_.n_num());
    bbox_lo_flat_.resize(bbox_lo_flat_.size() + n_num);
    bbox_hi_flat_.resize(bbox_hi_flat_.size() + n_num);

    if (has_diagnostics())
    {
        const Idx center = find_center(data_, indices_, low, high);
        nodes_[ni].center_idx = center;

        double radius_num = 0.0;
        for (Idx i = low; i < high; ++i)
        {
            double d_num = distance_num_partial(data_, center, indices_[i]);
            if (d_num > radius_num)
            {
                radius_num = d_num;
            }
        }
        nodes_[ni].radius_num = radius_num;
    }

    if (high - low <= leaf_size_)
    {
        const auto offset = static_cast<std::size_t>(ni) * n_num;
        auto node_lo = std::span<double>(bbox_lo_flat_).subspan(offset, n_num);
        auto node_hi = std::span<double>(bbox_hi_flat_).subspan(offset, n_num);
        fill_bbox(data_, indices_, node_lo, node_hi, low, high);
        nodes_[ni].cat_present.build(data_, indices_, low, high, has_diagnostics());
        return ni;
    }

    const int mid = low + (high - low) / 2;

    int num_axis = 0, cat_axis = 0;
    SplitScore num_score{}, cat_score{};
    bool has_num = best_num_axis_scored(data_, indices_, low, high, &num_axis, &num_score);
    bool has_cat = best_cat_axis_scored(data_, indices_, low, high, &cat_axis, &cat_score);

    bool use_num = has_num && (!has_cat || num_score >= cat_score);

    const auto split = [&](auto col) {
        const auto less = [&](int a, int b) {
            return col[a] < col[b] || (col[a] == col[b] && a < b);
        };
        std::copy(indices_.begin() + low, indices_.begin() + high, scratch.begin() + low);
        std::nth_element(
            scratch.begin() + low, scratch.begin() + mid, scratch.begin() + high, less);
        const int pivot = scratch[mid];
        // Preserve row order in both children, including for center sums.
        int left = low;
        int right = mid;
        for (int i = low; i < high; ++i)
        {
            const int row = indices_[i];
            scratch[less(row, pivot) ? left++ : right++] = row;
        }
        std::copy(scratch.begin() + low, scratch.begin() + high, indices_.begin() + low);
    };
    if (use_num)
    {
        split(data_.col_num_span(num_axis));
    }
    else
    {
        assert(has_cat);
        split(data_.col_cat_span(cat_axis));
    }

    const Idx left_ni = build(low, mid, scratch);
    const Idx right_ni = build(mid, high, scratch);

    std::span<double> parent_lo(bbox_lo_flat_.data() + static_cast<std::size_t>(ni) * n_num, n_num);
    std::span<double> parent_hi(bbox_hi_flat_.data() + static_cast<std::size_t>(ni) * n_num, n_num);

    nodes_[ni].left = left_ni;
    nodes_[ni].right = right_ni;

    merge_bbox(parent_lo,
               parent_hi,
               bbox_lo(left_ni),
               bbox_hi(left_ni),
               bbox_lo(right_ni),
               bbox_hi(right_ni));
    merge_cat_present(nodes_[ni], nodes_[left_ni], nodes_[right_ni]);

    return ni;
}

BallTree::BallTree(BallTree&& other) noexcept :
    data_(other.data_), leaf_size_(other.leaf_size_), summaries_(other.summaries_) {
    std::swap(metric_type_, other.metric_type_);
    std::swap(root_, other.root_);
    indices_.swap(other.indices_);
    nodes_.swap(other.nodes_);
    mreach_nodes_.swap(other.mreach_nodes_);
    bbox_lo_flat_.swap(other.bbox_lo_flat_);
    bbox_hi_flat_.swap(other.bbox_hi_flat_);
    set_dictionaries_.swap(other.set_dictionaries_);
    core_copy_.swap(other.core_copy_);
}

BallTree::BallTree(const Dataset& data, int leaf_size, Summaries summaries) :
    data_(data), leaf_size_(leaf_size), summaries_(summaries) {
    if (summaries != Summaries::Full && summaries != Summaries::SearchOnly)
    {
        mixdex::detail::fail<std::invalid_argument>("BallTree: unknown summary policy");
    }
    if (leaf_size <= 0)
    {
        mixdex::detail::fail<std::invalid_argument>("BallTree: leaf_size <= 0");
    }

    const int n = data.n_rows();
    if (n == 0)
    {
        return;
    }

    if (!data.category_sets().empty())
    {
        set_dictionaries_.resize(data.n_cat());
        for (const auto& [column, dictionary] : data.category_sets())
        {
            set_dictionaries_[column] = &dictionary;
        }
    }

    indices_.resize(n);
    std::iota(indices_.begin(), indices_.end(), 0);

    const std::size_t n_leaves = (static_cast<std::size_t>(n) + leaf_size - 1) / leaf_size;
    const int n_num = static_cast<int>(data.n_num());
    const std::size_t max_nodes =
        std::min(kTreeNodesPerLeafBound * n_leaves + kTreeNodesReserveSlack,
                 static_cast<std::size_t>(std::numeric_limits<int>::max()));
    nodes_.reserve(max_nodes);
    const auto bbox_size = detail::checked_size_product(max_nodes, static_cast<std::size_t>(n_num));
    bbox_lo_flat_.reserve(bbox_size);
    bbox_hi_flat_.reserve(bbox_size);

    std::vector<int> scratch(n);
    root_ = build(0, n, scratch);
}

}  // namespace mixdex
