/// @file test_numeric_contracts.cpp

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../src/algorithms/hdbscan/cond_tree_internal.hpp"
#include "../../src/data/revision.hpp"
#include "../../src/index/bound_diagnostics.hpp"
#include "mixdex/algorithms/outlier/knn_outlier.hpp"
#include "mixdex/algorithms/outlier/lof.hpp"
#include "mixdex/density/hierarchy.hpp"
#include "mixdex/index/ball_tree/ball_tree.hpp"
#include "mixdex/index/graph/find_k/find_k.hpp"
#include "mixdex/index/graph/knn_graph/knn_graph.hpp"
#include "mixdex/index/index.hpp"
#include "mixdex/mst/boruvka.hpp"
#include "mixdex/scale.hpp"
#include "mixdex/synthetic/synthetic.hpp"
#include "mixdex/utils/checked_arithmetic.hpp"
#include "mixdex/utils/constants.hpp"
#include "mixdex/utils/parallel.hpp"
#include "test_check.hpp"

namespace {

using namespace mixdex;
using mixdex::test::check_throws;

void check_revision_limit() {
    constexpr auto kMax = std::numeric_limits<std::uint64_t>::max();
    auto revision = kMax - 2;
    detail::advance_dataset_revision(revision);
    MIXDEX_CHECK(detail::capture_dataset_revision(revision) == kMax - 1);
    detail::advance_dataset_revision(revision);
    detail::advance_dataset_revision(revision);
    MIXDEX_CHECK(revision == kMax);
    check_throws<std::length_error>([&] {
        detail::capture_dataset_revision(revision);
    });
}

void check_bound_diagnostics() {
    const Dataset data(std::vector<NumFeature>{{{3.0, 0.0, 2.0, 1.0}}}, {}, {"x"});
    for (int leaf : {1, 4})
    {
        BallTree tree(data, leaf);
        tree.set_core_dist({0, 0, 0, 0});
        MIXDEX_CHECK(detail::check_mreach_leaf_bounds(tree, [&](int q, int r) {
                         return tree.lower_bound_mreach_node(q, r);
                     }).empty());
        auto violations = detail::check_mreach_leaf_bounds(tree, [](int, int) {
            return constants::kInf;
        });
        std::vector<std::pair<int, int>> pairs;
        bool reversed = false;
        for (const auto& [q, r, i, j, bound, distance] : violations)
        {
            MIXDEX_CHECK(tree.nodes()[q].is_leaf() && tree.nodes()[r].is_leaf());
            MIXDEX_CHECK(bound == constants::kInf && distance == tree.call_metric(i, j));
            pairs.emplace_back(std::min(i, j), std::max(i, j));
            reversed |= i > j;
        }
        if (leaf == 1)
        {
            MIXDEX_CHECK(reversed);
        }
        std::sort(pairs.begin(), pairs.end());
        const std::vector<std::pair<int, int>> expected{
            {0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}
        };
        MIXDEX_CHECK(pairs == expected);
    }
}

struct RecordingSearch {
    int count;
    mutable int requested{0};

    int n_rows() const {
        return count;
    }

    KnnLists knn_batch(int k) const {
        requested = k;
        return {};
    }
};

void check_test_tolerances() {
    constexpr double kInfValue = std::numeric_limits<double>::infinity();
    constexpr double kNanValue = std::numeric_limits<double>::quiet_NaN();
    MIXDEX_CHECK(test::close(kInfValue, kInfValue, 0.0));
    MIXDEX_CHECK(!test::close(kInfValue, -kInfValue, 0.0));
    MIXDEX_CHECK(!test::close(1.0, kInfValue, 0.0));
    MIXDEX_CHECK(!test::close(kNanValue, kNanValue, 0.0));
    MIXDEX_CHECK(test::close(0.0, 0.125, 0.125));
    MIXDEX_CHECK(test::close(100., 99., 0., 0.01));
    MIXDEX_CHECK(!test::close(100., 98., 0., 0.01));
}

void check_k_selection_limits() {
    constexpr int kMax = std::numeric_limits<int>::max();
    const RecordingSearch huge{kMax};
    MIXDEX_CHECK(!auto_select_k(huge, kMax - 1, kMax, 1.0) && huge.requested == kMax);
    MIXDEX_CHECK(!auto_select_k(RecordingSearch{0}, 1, 1, 1.0));
    MIXDEX_CHECK(!auto_select_k(RecordingSearch{4}, 2, 1, 1.0));
    MIXDEX_CHECK(!auto_select_k(RecordingSearch{4}, 2, 5, 1.0));

    const Dataset data(std::vector<NumFeature>{{{0.0, 1.0, 2.0, 3.0}}}, {}, {"x"});
    const Index index(data);
    MIXDEX_CHECK(min_connected_k({{{1, 1.0}}, {{0, 1.0}}}, 0) == -1);
    for (double invalid : {0.0, constants::kInf, std::numeric_limits<double>::quiet_NaN()})
    {
        MIXDEX_CHECK(!auto_select_k(index.search(), 1, 3, invalid));
    }
    const auto selected = auto_select_k(index.search(), 1, 3, std::numeric_limits<double>::max());
    MIXDEX_CHECK(selected && selected->k_star == 1 && selected->k_opt == 3);
    check_throws<std::invalid_argument>([&] {
        DensityHierarchy(data, 1, static_cast<HDBSCANMode>(-1), SearchMethod::BallTree);
    });
    check_throws<std::invalid_argument>([&] {
        LOF(index.shared(), 0);
    });
    const std::array<double, 1> query{0.5};
    check_throws<std::invalid_argument>([&] {
        knn_distance_scores(index.search(), query, {}, 1, 0);
    });
}

void check_complete_graph() {
    static_assert(detail::complete_graph_pair_count(0) == 0);
    static_assert(detail::complete_graph_pair_count(1) == 0);
    static_assert(detail::complete_graph_pair_count(46'342) == 1'073'767'311);
    static_assert(detail::complete_graph_pair_count(65'536) == 2'147'450'880);
    static_assert(detail::complete_graph_pair_count(65'537) == 2'147'516'416);

    const auto metric = [](int i, int j) {
        return static_cast<double>(j - i);
    };
    MIXDEX_CHECK(build_full_mreach_edges(Dataset{}, {}, metric).empty());
    const Dataset singleton({}, {}, 1, 0, 0, {}, {}, {});
    MIXDEX_CHECK(build_full_mreach_edges(singleton, {0.0}, metric).empty());

    const Dataset small(std::vector<NumFeature>{{{0.0, 1.0, 2.0, 3.0}}}, {}, {"x"});
    const auto edges = build_full_mreach_edges(small, {0.0, 4.0, 2.0, 1.0}, metric);
    const std::array expected{
        Edge{0, 1, 4},
        Edge{0, 2, 2},
        Edge{0, 3, 3},
        Edge{1, 2, 4},
        Edge{1, 3, 4},
        Edge{2, 3, 2},
    };
    MIXDEX_CHECK(edges.size() == expected.size());
    for (std::size_t i = 0; i < edges.size(); ++i)
    {
        MIXDEX_CHECK(edges[i].u == expected[i].u && edges[i].v == expected[i].v &&
                     edges[i].w == expected[i].w);
    }
    check_throws<std::invalid_argument>([&] {
        build_full_mreach_edges(small, {0.0, 1.0, 2.0}, metric);
    });
    check_throws<std::invalid_argument>([&] {
        build_full_mreach_edges(small, {0.0, 1.0, 2.0, 3.0, 4.0}, metric);
    });

    constexpr Idx kFirstUnsupported = 65'537;
    NumFeature unique;
    unique.array.resize(kFirstUnsupported);
    for (Idx i = 0; i < kFirstUnsupported; ++i)
    {
        unique.array[i] = static_cast<double>(i);
    }
    const Dataset large(std::vector<NumFeature>{std::move(unique)}, {}, {"x"});
    const std::vector<double> core(kFirstUnsupported, 0.0);
    check_throws<std::length_error>([&] {
        build_full_mreach_edges(large, core, metric);
    });
}

void check_dataset_validation_and_cleanup() {
    constexpr auto kMax = static_cast<std::size_t>(std::numeric_limits<Idx>::max());
    check_throws<std::length_error>([] {
        Dataset({}, {}, kMax + 1, 0, 0, {}, {}, {});
    });
    check_throws<std::length_error>([] {
        Dataset({}, {}, 0, kMax + 1, 0, {}, {}, {});
    });
    check_throws<std::length_error>([] {
        Dataset({}, {}, 0, 0, kMax + 1, {}, {}, {});
    });
    check_throws<std::length_error>([] {
        Dataset({}, {}, 0, kMax, 1, {}, {}, {});
    });
    check_throws<std::invalid_argument>([] {
        Dataset({}, {}, 1, 0, 1, {FeatureType::Categorical}, {}, {"c"});
    });
    check_throws<std::invalid_argument>([] {
        Dataset({1.0}, {}, 1, 1, 0, {FeatureType::Numeric}, {}, {"x"});
    });
    check_throws<std::invalid_argument>([] {
        Dataset({}, {0}, 1, 0, 1, {static_cast<FeatureType>(-1)}, {}, {"c"});
    });
    check_throws<std::invalid_argument>([] {
        Dataset(std::vector<NumFeature>{{{0.0, 1.0}}},
                std::vector<CategoricalFeature>{{{0}}},
                {"x", "c"});
    });
    check_throws<std::invalid_argument>([] {
        Dataset({}, std::vector<CategoricalFeature>{{{0, 1}}, {{0}}}, {"a", "b"});
    });

    check_throws<std::invalid_argument>([] {
        Dataset({1.0}, {}, 1, 1, 0, {FeatureType::Numeric}, {NumericType::Continuous}, {});
    });
    check_throws<std::invalid_argument>([] {
        Dataset({}, {0}, 1, 0, 1, {FeatureType::CategoricalSet}, {}, {"tags"});
    });
    const Dataset missing_categories(
        {}, std::vector<CategoricalFeature>{{{-1, -2, 0, 1}}}, {"labels"}, DatasetPolicy::Clean);
    MIXDEX_CHECK(missing_categories.preprocess_report().rows_dropped_missing == 2);
    MIXDEX_CHECK(!missing_categories.preprocess_report().empty());
    const Dataset duplicates_only(
        std::vector<NumFeature>{{{0.0, 0.0, 1.0}}}, {}, {"x"}, DatasetPolicy::Clean);
    MIXDEX_CHECK(!duplicates_only.preprocess_report().empty());
    const Dataset constant_only(std::vector<NumFeature>{{{0.0, 1.0}}, {{2.0, 2.0}}},
                                {},
                                {"x", "constant"},
                                DatasetPolicy::Clean);
    MIXDEX_CHECK(constant_only.preprocess_report().columns_dropped_constant_idx ==
                 std::vector<int>{1});
    MIXDEX_CHECK(!constant_only.preprocess_report().empty());

    const double missing = std::numeric_limits<double>::quiet_NaN();
    std::vector<std::string> warnings;
    const Dataset cleaned({0.0, 8.0, 0.0, 8.0, missing, 8.0, 1.0, 8.0},
                          {0, 0, 1, 1},
                          4,
                          2,
                          1,
                          {FeatureType::Numeric, FeatureType::Numeric, FeatureType::Categorical},
                          {NumericType::Continuous, NumericType::Continuous},
                          {"x", "constant", "c"},
                          DatasetPolicy::Clean,
                          [&](const std::string& message) {
                              warnings.push_back(message);
                              default_preprocess_warning_handler(message);
                          });
    MIXDEX_CHECK(cleaned.n_rows() == 2 && cleaned.n_num() == 1 && cleaned.n_cat() == 1);
    MIXDEX_CHECK(cleaned.preprocess_report().rows_dropped_missing == 1);
    MIXDEX_CHECK(cleaned.preprocess_report().rows_dropped_duplicate == 1);
    MIXDEX_CHECK(cleaned.preprocess_report().columns_dropped_constant_idx == std::vector<int>{1});
    MIXDEX_CHECK(warnings.size() == 3);
    MIXDEX_CHECK(warnings[0].find("missing") != std::string::npos);
    MIXDEX_CHECK(warnings[1].find("duplicate") != std::string::npos);
    MIXDEX_CHECK(warnings[2].find("constant") != std::string::npos);
    cleaned.validate();
}

void check_left_pair(const Dataset& data, Idx second) {
    const BallTree tree(data, 2, BallTree::Summaries::SearchOnly);
    const auto& rows = tree.indices();
    MIXDEX_CHECK(std::min(rows[0], rows[1]) == 0);
    MIXDEX_CHECK(std::max(rows[0], rows[1]) == second);
}

void check_seeded_coordinates() {
    const auto sample = make_synthetic(SyntheticParams{});
    const auto row = sample.dataset.row_num_span(0);
    MIXDEX_CHECK(row[0] == -0x1.27b99ed3ae23dp-3);
    MIXDEX_CHECK(row[1] == 0x1.f4f338b593dedp-6);
}

void check_canonical_split() {
    const std::vector<int> expected{1, 2, 4, 0, 3, 5};
    Dataset numeric({1, 0, 0, 1, 0, 0},
                    {0, 0, 1, 1, 2, 3},
                    6,
                    1,
                    1,
                    {FeatureType::Numeric, FeatureType::Categorical},
                    {NumericType::Continuous},
                    {"x", "code"});
    numeric.set_weights({10.0, 1.0});
    MIXDEX_CHECK(BallTree(numeric, 3).indices() == expected);

    Dataset categorical({},
                        {1, 0, 0, 0, 0, 1, 1, 1, 0, 2, 0, 3},
                        6,
                        0,
                        2,
                        {FeatureType::Categorical, FeatureType::Categorical},
                        {},
                        {"x", "code"});
    categorical.set_weights({10.0, 1.0});
    MIXDEX_CHECK(BallTree(categorical, 3).indices() == expected);

    const Dataset pair(
        {2, 0}, {}, 2, 1, 0, {FeatureType::Numeric}, {NumericType::Continuous}, {"x"});
    const BallTree tree(pair, 1);
    MIXDEX_CHECK(tree.nodes()[tree.root()].center_idx == 0);
}

void check_split_normalization() {
    // Unequal codes contribute four pairs. Numeric differences sum to 3.75.
    Dataset data({0.0, 0.125, 0.875, 1.0},
                 {0, 1, 0, 1},
                 4,
                 1,
                 1,
                 {FeatureType::Numeric, FeatureType::Categorical},
                 {NumericType::Continuous},
                 {"x", "code"});
    check_left_pair(data, 2);
    data.set_category_sets(0, {{0, 1}, {0, 1, 2}});
    check_left_pair(data, 2);
    data.set_weights({2.0, 1.0});
    check_left_pair(data, 1);
}

void check_split_range() {
    constexpr double kMax = std::numeric_limits<double>::max();
    constexpr double kTiny = std::numeric_limits<double>::denorm_min();
    const auto make_data = [](double a, double b) {
        return Dataset({-a, -b, -a, b, a, -b, a, b},
                       {},
                       4,
                       2,
                       0,
                       {FeatureType::Numeric, FeatureType::Numeric},
                       {NumericType::Continuous, NumericType::Continuous},
                       {"x", "y"});
    };
    check_left_pair(make_data(kMax / 2, kMax), 2);
    auto weighted = make_data(2.0, 3.0);
    weighted.set_weights({kMax / 2, kMax / 2});
    check_left_pair(weighted, 2);
    auto tiny = make_data(kTiny, 2 * kTiny);
    tiny.set_weights({0.01, 0.01});
    check_left_pair(tiny, 2);
    check_left_pair(make_data(1.0, 1.0), 1);
}

void check_sparse_category_codes() {
    constexpr Code kLargeCode = std::numeric_limits<Code>::max() - 1;
    const Dataset data({}, {1, kLargeCode, 0}, 3, 0, 1, {FeatureType::Categorical}, {}, {"x"});
    const BallTree tree(data, 1);
    MIXDEX_CHECK(tree.nodes()[tree.root()].center_idx == 2);
    const auto nearest = tree.knn(data.row(1), 1);
    MIXDEX_CHECK(nearest.size() == 1 && nearest.front().first == 1 && nearest.front().second == 0);
}

void check_external_set_bounds() {
    Dataset data({}, {0, 1, 2}, 3, 0, 1, {FeatureType::Categorical}, {}, {"tags"});
    data.set_category_sets(0, {{}, {1}, {1, 2}});
    BallTree original(data, 1);
    const BallTree tree(std::move(original));
    const std::array<Code, 1> unknown{3};
    const std::array<Code, 1> negative{-1};
    const std::array<std::vector<Code>, 1> members{{{1, 2, 3, 4}}};
    const int root = tree.root();
    MIXDEX_CHECK(tree.lower_bound_row(RowView{{}, unknown}, root) == 1.0);
    MIXDEX_CHECK(tree.lower_bound_row(RowView{{}, negative}, root) == 1.0);
    const RowView query{{}, unknown, members};
    MIXDEX_CHECK(tree.lower_bound_row(query, root) == 0.5);
    MIXDEX_CHECK(tree.knn(query, 1).front().first == 2);
}

void check_search_edge_cases() {
    Dataset data({}, {0, 1, 2}, 3, 0, 1, {FeatureType::Categorical}, {}, {"tags"});
    data.set_category_sets(0, {{}, {10}, {10, 20}});
    data.validate();
    const Index index(data);
    MIXDEX_CHECK(&index.dataset() == &data);
    const BallTree tree(data, 1);
    const std::array invalid_numbers{1.0};
    const std::array<Code, 1> valid_codes{0};
    check_throws<std::invalid_argument>([&] {
        tree.knn(RowView{invalid_numbers, valid_codes}, 1);
    });
    check_throws<std::invalid_argument>([&] {
        tree.knn(RowView{}, 1);
    });
    MIXDEX_CHECK(data.categorical_distance(0, -1, 0) == 1.0);
    MIXDEX_CHECK(data.categorical_distance(0, 0, -1) == 1.0);
    MIXDEX_CHECK(data.categorical_distance(0, 3, 0) == 1.0);
    MIXDEX_CHECK(data.categorical_distance(0, 0, 3) == 1.0);

    const std::array<Code, 1> query_members{10};
    MIXDEX_CHECK(data.categorical_distance(0, query_members, 2) == 0.5);
    MIXDEX_CHECK(data.categorical_distance(0, query_members, -1) == 1.0);
    MIXDEX_CHECK(data.categorical_distance(0, query_members, 3) == 1.0);

    NodeCatPresent present;
    MIXDEX_CHECK(present.empty());
    const std::vector<int> ids{0, 1, 2};
    present.build(data, ids, 0, 2);
    MIXDEX_CHECK(!present.empty() && present[0].size() == 2);
    constexpr std::array<std::pair<int, int>, 4> kInvalidRanges{
        std::pair{-1, 2},
        {0, -1},
        {0, 4},
        {2, 1},
    };
    for (const auto& [begin, end] : kInvalidRanges)
    {
        check_throws<std::invalid_argument>([&] {
            present.build(data, ids, begin, end);
        });
    }
    check_throws<std::invalid_argument>([&] {
        data.set_category_sets(-1, {{}, {10}, {10, 20}});
    });
    check_throws<std::invalid_argument>([&] {
        data.set_category_sets(1, {{}, {10}, {10, 20}});
    });
    check_throws<std::invalid_argument>([&] {
        data.set_category_sets(0, {{}});
    });
    MIXDEX_CHECK(boruvka(std::vector<Edge>{}, 0).empty());
    MIXDEX_CHECK(Edge(0, 1, 1.0) < Edge(0, 2, 2.0));

    const auto search = make_mreach_search(data, SearchMethod::BruteForce, 1);
    search->set_core_dist({0.0, 0.0, 0.0});
    check_throws<std::invalid_argument>([&] {
        search->check_external_ready();
    });
    MIXDEX_CHECK(min_connected_k({}, 1) == -1);
    MIXDEX_CHECK(min_connected_k({{{1, 0.1}}, {{0, 0.1}}, {}}, 1) == -1);
    MIXDEX_CHECK(min_connected_k({{{1, 0.1}}, {{0, 0.1}}}, 1) == 1);
    MIXDEX_CHECK(!auto_select_k(*search, 0, 2, 2.0));
    check_throws<std::invalid_argument>([] {
        LOF(nullptr, 1);
    });
    check_throws<std::invalid_argument>([&] {
        LOF(index.shared(), 3);
    });
    MIXDEX_CHECK(index.search().has_neighbours_within(0, 0.0, 0));
    const std::array invalid_numeric_row{1.0};
    check_throws<std::invalid_argument>([&] {
        Scaler{}.transform_rows(invalid_numeric_row, 1);
    });
}

void check_synthetic_limits() {
    constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
    constexpr double kInf = std::numeric_limits<double>::infinity();
    constexpr std::size_t kOversized =
        static_cast<std::size_t>(std::numeric_limits<Idx>::max()) + 1;
    auto invalid_double = [](double SyntheticParams::* field, double value) {
        SyntheticParams p;
        p.*field = value;
        check_throws<std::invalid_argument>([&] {
            make_synthetic(p);
        });
    };
    auto invalid_dimensions = [](SyntheticParams params) {
        check_throws<std::invalid_argument>([&] {
            make_synthetic(params);
        });
    };
    invalid_dimensions(SyntheticParams{.n = 0});
    invalid_dimensions(SyntheticParams{.d_num = 0});
    invalid_dimensions(SyntheticParams{.n_clusters = 0});
    invalid_dimensions(SyntheticParams{.cardinality = 1});
    invalid_double(&SyntheticParams::p_cat, kNan);
    invalid_double(&SyntheticParams::p_cat, -0.5);
    invalid_double(&SyntheticParams::p_cat, 1.5);
    invalid_double(&SyntheticParams::cluster_density, kNan);
    invalid_double(&SyntheticParams::cluster_density, 0.5);
    invalid_double(&SyntheticParams::elongation, kInf);
    invalid_double(&SyntheticParams::elongation, 0.5);
    invalid_double(&SyntheticParams::cluster_std, kInf);
    invalid_double(&SyntheticParams::cluster_std, 0.0);
    invalid_double(&SyntheticParams::separation, kInf);
    invalid_double(&SyntheticParams::cat_separation, kNan);

    SyntheticParams p;
    p.n = kOversized;
    check_throws<std::length_error>([&] {
        make_synthetic(p);
    });
    p.n = 30;
    p.d_num = kOversized;
    check_throws<std::length_error>([&] {
        make_synthetic(p);
    });
    p.d_num = 2;
    p.p_cat = std::nextafter(1.0, 0.0);
    check_throws<std::length_error>([&] {
        make_synthetic(p);
    });
    p.p_cat = 0.0;
    p.elongation = std::numeric_limits<double>::max();
    p.cluster_std = 2.0;
    check_throws<std::overflow_error>([&] {
        make_synthetic(p);
    });
}

static_assert(sizeof(Idx) == 4 && sizeof(Code) == 4 && sizeof(Count) == 8);
static_assert(std::is_signed_v<Idx> && std::is_unsigned_v<Count>);
static_assert(kInvalidIdx == -1);

void check_floating_comparisons() {
    const double inf = constants::kInf;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    MIXDEX_CHECK(constants::f_equal(inf, inf));
    MIXDEX_CHECK(constants::f_equal(-inf, -inf));
    MIXDEX_CHECK(!constants::f_equal(inf, -inf));
    MIXDEX_CHECK(!constants::f_equal(inf, 1));
    MIXDEX_CHECK(!constants::f_equal(1, -inf));
    MIXDEX_CHECK(!constants::f_equal(nan, nan));
    MIXDEX_CHECK(!constants::f_equal(nan, 1));
    MIXDEX_CHECK(!constants::f_equal(1, nan));
    MIXDEX_CHECK(constants::f_equal(0, -0.0));
    MIXDEX_CHECK(constants::f_equal(1, 1 + 1e-10));
    MIXDEX_CHECK(!constants::f_equal(1, 2));
}

void check_checked_arithmetic() {
    const auto imax = std::numeric_limits<Idx>::max();
    MIXDEX_CHECK(detail::checked_index_size(imax) == imax);
    check_throws<std::length_error>([&] {
        detail::checked_index_size(static_cast<std::size_t>(imax) + 1);
    });
    const auto smax = std::numeric_limits<std::size_t>::max();
    MIXDEX_CHECK(detail::checked_size_product(smax, 1) == smax);
    MIXDEX_CHECK(detail::checked_size_product(smax, 0) == 0);
    check_throws<std::length_error>([&] {
        detail::checked_size_product(smax, 2);
    });

    const Count cmax = std::numeric_limits<Count>::max();
    Count c = cmax - 1;
    detail::add_count(c);
    MIXDEX_CHECK(c == cmax);
    check_throws<std::overflow_error>([&] {
        detail::add_count(c);
    });
    MIXDEX_CHECK(c == cmax);
    std::atomic<Count> atomic{cmax - 1};
    detail::increment_count(atomic);
    check_throws<std::overflow_error>([&] {
        detail::increment_count(atomic);
    });
    MIXDEX_CHECK(atomic.load() == cmax);
}

void check_chunk_boundaries() {
    const auto imax = std::numeric_limits<Idx>::max();
    MIXDEX_CHECK(chunk_begin(imax, imax, imax) == imax);
    MIXDEX_CHECK(chunk_begin(10, 3, 1) == 3);
    check_throws<std::invalid_argument>([] {
        chunk_begin(-1, 1, 0);
    });
    check_throws<std::invalid_argument>([] {
        chunk_begin(1, 0, 0);
    });
    check_throws<std::invalid_argument>([] {
        chunk_begin(1, 2, -1);
    });
    check_throws<std::invalid_argument>([] {
        chunk_begin(1, 2, 3);
    });
}

void check_condensed_tree_size_limits() {
    const auto imax = std::numeric_limits<Idx>::max();
    const double inf = constants::kInf;
    int next = imax - 1;
    MIXDEX_CHECK(detail::allocate_cluster_id(next) == imax - 1);
    check_throws<std::length_error>([&] {
        detail::allocate_cluster_id(next);
    });
    MIXDEX_CHECK(next == imax);
    int invalid_id = -1;
    check_throws<std::length_error>([&] {
        detail::allocate_cluster_id(invalid_id);
    });
    std::vector<CondRow> rows;
    std::vector<double> birth;
    std::vector<int> final;
    check_throws<std::length_error>([&] {
        build_condensed_tree({}, imax, 1, {}, rows, birth, next, final);
    });
    check_throws<std::invalid_argument>([&] {
        build_condensed_tree({}, -1, 1, {}, rows, birth, next, final);
    });
    // Infinite weights form a group and must not stall equal-weight scanning.
    build_condensed_tree({Edge{0, 1, inf}}, 2, 1, {0, 0}, rows, birth, next, final);
    MIXDEX_CHECK(final.size() == 2);
}

void check_boruvka_inputs() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    check_throws<std::invalid_argument>([] {
        boruvka({}, -1);
    });
    for (const Edge& edge : {Edge{-1, 0, 1}, Edge{2, 0, 1}, Edge{0, -1, 1}, Edge{0, 2, 1}})
    {
        check_throws<std::invalid_argument>([&] {
            boruvka({edge}, 2);
        });
    }
    check_throws<std::invalid_argument>([&] {
        boruvka({Edge{0, 1, nan}}, 2);
    });
    // A generic MST still accepts negative weights.
    MIXDEX_CHECK(boruvka({Edge{0, 1, -2}}, 2).size() == 1);
}

}  // namespace

int main() {
    check_synthetic_limits();
    check_floating_comparisons();
    check_checked_arithmetic();
    check_chunk_boundaries();
    check_condensed_tree_size_limits();
    check_boruvka_inputs();
    check_revision_limit();
    check_bound_diagnostics();
    check_test_tolerances();
    check_k_selection_limits();
    check_complete_graph();
    check_dataset_validation_and_cleanup();
    check_external_set_bounds();
    check_search_edge_cases();
    check_seeded_coordinates();
    check_canonical_split();
    check_split_normalization();
    check_split_range();
    check_sparse_category_codes();
    return 0;
}
