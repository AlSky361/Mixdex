/// @file test_distance_extremes.cpp

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "mixdex/distance.hpp"
#include "mixdex/index/ball_tree/ball_tree.hpp"
#include "test_check.hpp"

using namespace mixdex;

namespace {
void near(double actual, double expected) {
    MIXDEX_CHECK(std::isfinite(actual));
    MIXDEX_CHECK(mixdex::test::close(actual / expected, 1.0, 2e-14));
}

Dataset numeric(std::vector<double> values) {
    const auto n = values.size();
    return Dataset(
        std::move(values), {}, n, 1, 0, {FeatureType::Numeric}, {NumericType::Continuous}, {"x"});
}

void check_cutoffs(const Dataset& data) {
    const double full = distance(data, 0, 1);
    for (double bound : {0.0, full / 2, full, std::numeric_limits<double>::infinity()})
    {
        const double limited = distance_bounded(data, data.row(0), 1, bound);
        MIXDEX_CHECK(!std::isnan(limited));
        if (limited <= bound)
        {
            MIXDEX_CHECK(limited == full);
        }
        else
        {
            MIXDEX_CHECK(full > bound);
        }
    }
}

void check_distance_recovery() {
    const double largest = std::numeric_limits<double>::max();
    auto weighted = numeric({0, 3});
    weighted.set_weights({largest / 2});
    near(distance(weighted, 0, 1), 3);
    near(distance_num_partial(weighted, 0, 1), 3);
    MIXDEX_CHECK(distance(weighted, 0, 0) == 0);
    check_cutoffs(weighted);

    Dataset summed({0, 0, 1e308, 1e308},
                   {},
                   2,
                   2,
                   0,
                   {FeatureType::Numeric, FeatureType::Numeric},
                   {NumericType::Continuous, NumericType::Continuous},
                   {"a", "b"});
    near(distance(summed, 0, 1), 1e308);
    near(distance_num_partial(summed, 0, 1), 1e308);
    check_cutoffs(summed);

    Dataset difference({-largest, largest},
                       {0, 1},
                       2,
                       1,
                       1,
                       {FeatureType::Numeric, FeatureType::Categorical},
                       {NumericType::Continuous},
                       {"x", "c"});
    difference.set_weights({1, 3});
    near(distance(difference, 0, 1), largest / 2);
    near(distance_num_partial(difference, 0, 1), largest / 2);
    check_cutoffs(difference);

    Dataset tail({0, 1.5},
                 {0, 1},
                 2,
                 1,
                 1,
                 {FeatureType::Numeric, FeatureType::Categorical},
                 {NumericType::Continuous},
                 {"x", "c"});
    tail.set_weights({largest / 2, largest / 2});
    near(distance(tail, 0, 1), 1.25);
    check_cutoffs(tail);

    const auto unrepresentable = numeric({-largest, largest});
    MIXDEX_CHECK(std::isinf(distance(unrepresentable, 0, 1)));
    check_cutoffs(unrepresentable);
}

void check_zero_term_during_overflow_recovery() {
    const double largest = std::numeric_limits<double>::max();
    Dataset data({0, 1, 3, 1, 7, 2},
                 {},
                 3,
                 2,
                 0,
                 {FeatureType::Numeric, FeatureType::Numeric},
                 {NumericType::Continuous, NumericType::Continuous},
                 {"x", "y"});
    data.set_weights({largest / 2, 1});
    near(distance(data, 0, 1), 3);
    check_cutoffs(data);
}

void check_external_set_overflow() {
    const double largest = std::numeric_limits<double>::max();
    Dataset data({0, 3},
                 {0, 1},
                 2,
                 1,
                 1,
                 {FeatureType::Numeric, FeatureType::Categorical},
                 {NumericType::Continuous},
                 {"x", "set"});
    data.set_category_sets(0, {{0, 1}, {2}});
    data.set_weights({largest / 2, largest / 2});

    const std::array<double, 1> numbers{3};
    const std::array<Code, 1> codes{0};
    const std::array<std::vector<Code>, 1> sets{std::vector<Code>{1, 3}};
    const RowView query{numbers, codes, sets};

    // The numerator overflows; external sets still use Jaccard after recovery.
    near(distance(data, query, 0), 11.0 / 6.0);
    near(distance_bounded(data, query, 0, 3.0), 11.0 / 6.0);
}

void check_extreme_tree_range() {
    const double largest = std::numeric_limits<double>::max();
    for (double lo : {0.0, -largest})
    {
        const auto data = numeric({lo, largest});
        const BallTree tree(data, 1);
        for (int i = 0; i < static_cast<int>(tree.nodes().size()); ++i)
        {
            const auto& node = tree.nodes()[i];
            for (int p = node.low; p < node.high; ++p)
            {
                MIXDEX_CHECK(tree.lower_bound(1, i) <= distance(data, 1, tree.indices()[p]));
            }
        }
        auto nearest = tree.knn(0, 1);
        MIXDEX_CHECK(nearest.size() == 1 && nearest.front().first == 1);
    }
}

double reference_mreach_minimum(const BallTree& tree, int first_node, int second_node) {
    double minimum = std::numeric_limits<double>::infinity();
    const auto& q = tree.nodes()[first_node];
    const auto& r = tree.nodes()[second_node];
    for (int i = q.low; i < q.high; ++i)
    {
        for (int j = r.low; j < r.high; ++j)
        {
            minimum = std::min(
                minimum,
                std::max(1.0, distance(tree.dataset(), tree.indices()[i], tree.indices()[j])));
        }
    }
    return minimum;
}

void check_bounds() {
    std::vector<double> values;
    for (int i = 0; i < 24; ++i)
    {
        values.push_back(i);
    }
    auto data = numeric(std::move(values));
    data.set_weights({std::ldexp(1.0, 1020)});
    BallTree tree(data, 2);
    std::vector<double> core(data.n_rows(), 1.0);
    tree.set_core_dist(core);
    for (int q = 0; q < data.n_rows(); ++q)
    {
        for (int ni = 0; ni < static_cast<int>(tree.nodes().size()); ++ni)
        {
            const auto& node = tree.nodes()[ni];
            double minimum = std::numeric_limits<double>::infinity();
            for (int pos = node.low; pos < node.high; ++pos)
            {
                minimum = std::min(minimum, distance(data, q, tree.indices()[pos]));
            }
            MIXDEX_CHECK(tree.lower_bound(q, ni) <= minimum);
        }
    }
    for (int qi = 0; qi < static_cast<int>(tree.nodes().size()); ++qi)
    {
        for (int ri = 0; ri < static_cast<int>(tree.nodes().size()); ++ri)
        {
            MIXDEX_CHECK(tree.lower_bound_mreach_node(qi, ri) <=
                         reference_mreach_minimum(tree, qi, ri));
        }
    }
}

void check_subnormal_pruning() {
    const double step = std::numeric_limits<double>::denorm_min();
    Dataset data({11 * step, 3 * step, -7 * step, -12 * step},
                 {0, 1, 1, 1},
                 4,
                 1,
                 1,
                 {FeatureType::Numeric, FeatureType::Categorical},
                 {NumericType::Continuous},
                 {"x", "set"});
    data.set_category_sets(0, {{0}, {1}});
    data.set_weights({0.4, 0.6});

    const BallTree tree(data, 2);
    const std::array<double, 1> numbers{-3 * step};
    const std::array<Code, 1> codes{1};
    const RowView query{numbers, codes};
    const std::array<unsigned char, 4> active{1, 1, 1, 1};
    const double radius = 2 * step;
    const std::vector<std::pair<int, double>> tied{{1, radius}, {2, radius}};
    const std::vector<std::pair<int, double>> nearest{tied.front()};

    MIXDEX_CHECK(distance(data, query, 1) == radius);
    MIXDEX_CHECK(distance(data, query, 2) == radius);
    MIXDEX_CHECK(tree.knn(query, 1) == nearest);
    MIXDEX_CHECK(tree.knn_filtered(query, 1, active) == nearest);
    MIXDEX_CHECK(tree.radius_query(query, radius) == tied);

    for (int ni = 0; ni < static_cast<int>(tree.nodes().size()); ++ni)
    {
        const auto& node = tree.nodes()[ni];
        const double bound = tree.lower_bound_row(query, ni);
        for (int pos = node.low; pos < node.high; ++pos)
        {
            MIXDEX_CHECK(bound <= distance(data, query, tree.indices()[pos]));
        }
    }
}
}  // namespace

int main() {
    check_distance_recovery();
    check_zero_term_during_overflow_recovery();
    check_external_set_overflow();
    check_extreme_tree_range();
    check_bounds();
    check_subnormal_pruning();
    return 0;
}
