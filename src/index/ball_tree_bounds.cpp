/// @file ball_tree_bounds.cpp

// Method references: docs/references.md#spanning-trees-and-dual-tree-search
#include <algorithm>
#include <bit>
#include <cmath>

#include "../distance_range.hpp"
#include "mixdex/density/mreach/mreach.hpp"
#include "mixdex/distance.hpp"
#include "mixdex/index/ball_tree/ball_tree.hpp"
#include "mixdex/utils/aliases.hpp"
#include "mixdex/utils/constants.hpp"

using namespace mixdex::constants;

namespace mixdex {

void BallTree::set_core_dist(const std::vector<double>& cd) {
    check_core_distances(cd);
    // Prepare both buffers before changing the active metric.
    std::vector<double> core = cd;
    std::vector<MReachNode> summaries(nodes_.size());
    const auto ordinary = [this](Idx i, Idx j) {
        return mixdex::distance(data_, i, j);
    };
    for (Idx ni = static_cast<int>(nodes_.size()) - 1; ni >= 0; --ni)
    {
        const Node& node = nodes_[ni];
        auto& summary = summaries[ni];
        summary.min_core = node.is_leaf() ? kInf
                                          : std::min(summaries[node.left].min_core,
                                                     summaries[node.right].min_core);
        if (!has_diagnostics() && !node.is_leaf())
        {
            continue;
        }
        for (Idx pos = node.low; pos < node.high; ++pos)
        {
            const Idx point = indices_[pos];
            if (node.is_leaf())
            {
                summary.min_core = std::min(summary.min_core, core[point]);
            }
            if (has_diagnostics())
            {
                summary.radius = std::max(summary.radius,
                                          mreach_distance(core, node.center_idx, point, ordinary));
            }
        }
    }
    core_copy_ = std::move(core);
    mreach_nodes_ = std::move(summaries);
    metric_type_ = MetricType::MReach;
}

namespace {

double lower_weighted_product(double weight, double delta) {
    const double product = weight * delta;
    // Stay below the exact product even when the distance uses a fused sum.
    return weight == 1.0 || delta == 0.0 || delta == 1.0 ? product : std::nextafter(product, 0.0);
}

using SizeRange = NodeCatPresent::SizeRange;

double set_gap(const SizeRange& a, const SizeRange& b) {
    auto common = std::min(a.high, b.high);
    if (a.possible != SizeRange::kUnrestricted && b.possible != SizeRange::kUnrestricted)
    {
        const auto shared = static_cast<std::size_t>(std::popcount(a.possible & b.possible));
        common = std::min(common, shared);
    }
    // Maximum similarity occurs at the largest feasible intersection.
    const auto total = std::max(a.low, common) + std::max(b.low, common) - common;
    return total == 0 ? 0.0 : static_cast<double>(total - common) / static_cast<double>(total);
}

double query_gap(const RowView& q,
                 Idx k,
                 const std::vector<std::vector<Code>>& dictionary,
                 const SizeRange& sizes) {
    const auto code = q.cat[k];
    if (q.cat_sets.empty() && (code < 0 || static_cast<std::size_t>(code) >= dictionary.size()))
    {
        return 1.0;
    }
    const auto& members = q.cat_sets.empty() ? dictionary[code] : q.cat_sets[k];
    const auto mask = sizes.possible == SizeRange::kUnrestricted ? SizeRange::kUnrestricted
                                                                 : SizeRange::member_mask(members);
    return set_gap({members.size(), members.size(), mask}, sizes);
}

double distance_lb(const Dataset& data,
                   const RowView& q_row,
                   const BallTree::Node& node,
                   std::span<const double> bbox_lo,
                   std::span<const double> bbox_hi,
                   double* order = nullptr) {
    const Idx n_num = data.n_num();
    const Idx n_cat = data.n_cat();
    const Idx d = n_num + n_cat;
    if (d == 0)
    {
        return 0.0;
    }

    const double inv_weight_sum =
        data.has_weights() ? data.inv_weights_sum() : 1.0 / static_cast<double>(d);
    const auto q_num = q_row.num;

    double max_delta = 1.0;
    double bbox_sum = 0.0;
    for (Idx k = 0; k < n_num; ++k)
    {
        const double q = q_num[k];
        const double right = q - bbox_hi[k], left = bbox_lo[k] - q;
        const double delta = std::max({0.0, right, left});
        max_delta = std::max({max_delta, std::abs(right), std::abs(left)});
        bbox_sum += lower_weighted_product(data.weight(k), delta);
    }

    if (n_num > 0 &&
        !detail::distance_range_fits(
            max_delta, static_cast<std::size_t>(d), inv_weight_sum, data.has_weights()))
    {
        return 0.0;
    }

    // Keep the box traversal order while pruning with the stronger bound.
    double order_sum = bbox_sum;
    std::size_t set = 0;
    for (Idx k = 0; k < n_cat; ++k)
    {
        const auto it = data.category_sets().find(k);
        const double weight = data.weight(n_num + k);
        if (it != data.category_sets().end())
        {
            const double gap = query_gap(q_row, k, it->second, node.cat_present.set_sizes()[set++]);
            bbox_sum += lower_weighted_product(weight, gap);
        }
        else if (!node.cat_present[k].contains(q_row.cat[k]))
        {
            bbox_sum += weight;
            order_sum += weight;
        }
    }
    if (order)
    {
        *order = order_sum * inv_weight_sum;
    }

    return bbox_sum * inv_weight_sum;
}

}  // namespace

BallTree::SearchBounds BallTree::knn_bounds(const RowView& q, Idx query_idx, Idx node_idx) const {
    if (core_dist() || data_.category_sets().empty())
    {
        const double bound = lb_node(q, query_idx, node_idx);
        return {bound, bound};
    }
    double order = 0.0;
    const double prune =
        distance_lb(data_, q, nodes()[node_idx], bbox_lo(node_idx), bbox_hi(node_idx), &order);
    return {order, prune};
}

double BallTree::lower_bound_row(const RowView& q, Idx node_idx) const {
    return distance_lb(data_, q, nodes()[node_idx], bbox_lo(node_idx), bbox_hi(node_idx));
}

double BallTree::lower_bound(Idx query_idx, Idx node_idx) const {
    return lower_bound_row(data_.row(query_idx), node_idx);
}

double BallTree::lb_node(const RowView& q, Idx query_idx, Idx node_idx) const {
    return core_dist() ? lower_bound_mreach(query_idx, node_idx) : lower_bound_row(q, node_idx);
}

double BallTree::lower_bound_mreach(Idx query_idx, Idx node_idx) const {
    double lb_g = lower_bound(query_idx, node_idx);
    double lb_cq = (*core_dist())[query_idx];
    double lb_cn = mreach_nodes_[node_idx].min_core;
    return std::max({lb_g, lb_cq, lb_cn});
}

double BallTree::lower_bound_mreach_node(Idx qnode_idx, Idx rnode_idx) const {
    const BallTree::Node& qnode = nodes()[qnode_idx];
    const BallTree::Node& rnode = nodes()[rnode_idx];
    const MReachNode& qmr = mreach_nodes_[qnode_idx];
    const MReachNode& rmr = mreach_nodes_[rnode_idx];

    const Idx n_num = data_.n_num();
    const Idx n_cat = data_.n_cat();
    const Idx d = n_num + n_cat;
    const double min_core = std::max(qmr.min_core, rmr.min_core);
    if (d == 0)
    {
        return min_core;
    }

    const double inv_weight_sum =
        data_.has_weights() ? data_.inv_weights_sum() : 1.0 / static_cast<double>(d);

    auto q_lo = bbox_lo(qnode_idx);
    auto q_hi = bbox_hi(qnode_idx);
    auto r_lo = bbox_lo(rnode_idx);
    auto r_hi = bbox_hi(rnode_idx);

    double max_delta = 1.0;
    double bbox_sum = 0.0;
    for (Idx k = 0; k < n_num; ++k)
    {
        const double right = r_lo[k] - q_hi[k], left = q_lo[k] - r_hi[k];
        const double delta = std::max({0.0, right, left});
        max_delta = std::max({max_delta, std::abs(right), std::abs(left)});
        bbox_sum += lower_weighted_product(data_.weight(k), delta);
    }

    if (n_num > 0 &&
        !detail::distance_range_fits(
            max_delta, static_cast<std::size_t>(d), inv_weight_sum, data_.has_weights()))
    {
        return min_core;
    }

    std::size_t set = 0;
    for (Idx k = 0; k < n_cat; ++k)
    {
        if (data_.category_sets().contains(k))
        {
            const double gap =
                set_gap(qnode.cat_present.set_sizes()[set], rnode.cat_present.set_sizes()[set]);
            bbox_sum += lower_weighted_product(data_.weight(n_num + k), gap);
            ++set;
        }
        else if (!qnode.cat_present[k].intersects(rnode.cat_present[k]))
        {
            bbox_sum += data_.weight(n_num + k);
        }
    }

    return std::max(bbox_sum * inv_weight_sum, min_core);
}

}  // namespace mixdex
