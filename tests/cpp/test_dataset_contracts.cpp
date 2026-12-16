/// @file test_dataset_contracts.cpp

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "allocation_failure.hpp"
#include "mixdex/data/dataset_revision.hpp"
#include "mixdex/index/index.hpp"
#include "mixdex/scale.hpp"
#include "mixdex/types.hpp"
#include "test_check.hpp"

namespace {
using namespace mixdex;
using mixdex::test::check_throws;
using mixdex::test::check_throws_containing;

void check_empty_schema(const Dataset& data, int numeric, int categorical) {
    MIXDEX_CHECK(data.empty() && data.n_rows() == 0);
    MIXDEX_CHECK(data.n_num() == numeric && data.n_cat() == categorical);
    MIXDEX_CHECK(data.n_cols() == numeric + categorical);
    MIXDEX_CHECK(data.num_data().empty() && data.cat_data().empty());
    MIXDEX_CHECK(data.preprocess_report().empty());
    for (int k = 0; k < numeric; ++k)
    {
        MIXDEX_CHECK(data.feat_type(k) == FeatureType::Numeric);
        MIXDEX_CHECK(data.num_type(k) == NumericType::Discrete);
        MIXDEX_CHECK(data.feat_name(k) == "n" + std::to_string(k));
        auto col = data.col_num_span(k);
        MIXDEX_CHECK(col.empty() && col.begin() == col.end());
        MIXDEX_CHECK(col.to_vector().empty());
        col.copy_to(std::span<double>{});
    }
    for (int k = 0; k < categorical; ++k)
    {
        MIXDEX_CHECK(data.feat_type(numeric + k) == FeatureType::Categorical);
        MIXDEX_CHECK(data.feat_name(numeric + k) == "c" + std::to_string(k));
        MIXDEX_CHECK(data.categories_size(k) == 0);
        auto col = data.col_cat_span(k);
        MIXDEX_CHECK(col.empty() && col.begin() == col.end());
        MIXDEX_CHECK(col.to_vector().empty());
        col.copy_to(std::span<int>{});
    }
    data.validate();
}

void check_empty_constructor(DatasetPolicy policy, int numeric, int categorical) {
    std::vector<NumFeature> nums(numeric);
    for (auto& feature : nums)
    {
        feature.type = NumericType::Discrete;
    }
    std::vector<CategoricalFeature> cats(categorical);
    std::vector<FeatureType> types(numeric, FeatureType::Numeric);
    types.insert(types.end(), categorical, FeatureType::Categorical);
    std::vector<std::string> names;
    for (int k = 0; k < numeric; ++k)
    {
        names.push_back("n" + std::to_string(k));
    }
    for (int k = 0; k < categorical; ++k)
    {
        names.push_back("c" + std::to_string(k));
    }
    int warnings = 0;
    auto on_warning = [&](const std::string&) {
        ++warnings;
    };
    Dataset columns(nums, cats, names, policy, on_warning);
    Dataset flat({},
                 {},
                 0,
                 numeric,
                 categorical,
                 types,
                 std::vector<NumericType>(numeric, NumericType::Discrete),
                 names,
                 policy,
                 on_warning);
    check_empty_schema(columns, numeric, categorical);
    check_empty_schema(flat, numeric, categorical);
    MIXDEX_CHECK(warnings == 0);
}

void check_empty_constructors() {
    for (auto policy : {DatasetPolicy::Strict, DatasetPolicy::Clean, DatasetPolicy::KeepConstants})
    {
        for (int numeric : {0, 2})
        {
            for (int categorical : {0, 2})
            {
                check_empty_constructor(policy, numeric, categorical);
            }
        }
    }
}

void check_invalid_policies() {
    for (int value : {-1, 3, 123})
    {
        auto policy = static_cast<DatasetPolicy>(value);
        int warnings = 0;
        auto on_warning = [&](const std::string&) {
            ++warnings;
        };
        // Invalid policies must not silently remove duplicates.
        check_throws<std::invalid_argument>(
            [&] {
                Dataset({1, 1, 2},
                        {},
                        3,
                        1,
                        0,
                        {FeatureType::Numeric},
                        {NumericType::Continuous},
                        {"x"},
                        policy,
                        on_warning);
            },
            "invalid DatasetPolicy");
        check_throws<std::invalid_argument>(
            [&] {
                Dataset(std::vector<NumFeature>{{{1, 1, 2}, NumericType::Continuous}},
                        {},
                        {"x"},
                        policy,
                        on_warning);
            },
            "invalid DatasetPolicy");
        check_throws<std::invalid_argument>(
            [&] {
                Dataset({}, {}, {}, policy, on_warning);
            },
            "invalid DatasetPolicy");
        check_throws<std::invalid_argument>(
            [&] {
                Dataset({}, {}, 0, 0, 0, {}, {}, {}, policy, on_warning);
            },
            "invalid DatasetPolicy");
        MIXDEX_CHECK(warnings == 0);
    }
}

void check_malformed_empty_inputs() {
    check_throws<std::invalid_argument>([] {
        Dataset({}, {}, 0, 1, 0, {FeatureType::Numeric}, {NumericType::Continuous}, {});
    });
    check_throws<std::invalid_argument>([] {
        Dataset({}, {}, 0, 1, 0, {FeatureType::Categorical}, {NumericType::Continuous}, {"x"});
    });
    check_throws<std::invalid_argument>([] {
        Dataset({1}, {}, 0, 1, 0, {FeatureType::Numeric}, {NumericType::Continuous}, {"x"});
    });
    check_throws<std::invalid_argument>([] {
        Dataset({}, {}, 0, 1, 0, {FeatureType::Numeric}, {static_cast<NumericType>(123)}, {"x"});
    });
    check_throws<std::invalid_argument>([] {
        Dataset(
            std::vector<NumFeature>{{{}, NumericType::Continuous}, {{1}, NumericType::Continuous}},
            {},
            {"x", "y"});
    });
    check_throws<std::invalid_argument>([] {
        Dataset({}, std::vector<CategoricalFeature>{{{}}}, {});
    });
}

void check_nonempty_policies() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<NumFeature> nums{
        {{1, 1, nan, 3, 4}, NumericType::Continuous}, {{5, 5, 5, 5, 5}, NumericType::Discrete}
    };
    std::vector<CategoricalFeature> cats{{{10, 10, 1000000, 20, 10}}};
    Dataset columns(nums, cats, {"x", "constant", "kind"}, DatasetPolicy::Clean, {});
    Dataset flat({1, 5, 1, 5, nan, 5, 3, 5, 4, 5},
                 {10, 10, 1000000, 20, 10},
                 5,
                 2,
                 1,
                 {FeatureType::Numeric, FeatureType::Numeric, FeatureType::Categorical},
                 {NumericType::Continuous, NumericType::Discrete},
                 {"x", "constant", "kind"},
                 DatasetPolicy::Clean,
                 {});
    for (const Dataset* data : {&columns, &flat})
    {
        data->validate();
        MIXDEX_CHECK(data->n_rows() == 3 && data->n_num() == 1 && data->n_cat() == 1);
        MIXDEX_CHECK(data->categories_size(0) == 21);
        const auto& report = data->preprocess_report();
        MIXDEX_CHECK(report.rows_dropped_missing == 1 && report.rows_dropped_duplicate == 1);
        MIXDEX_CHECK(report.columns_dropped_constant_idx == std::vector<int>{1});
    }
    MIXDEX_CHECK(columns.num_data() == flat.num_data() && columns.cat_data() == flat.cat_data());
    check_throws<std::invalid_argument>([&] {
        Dataset(nums, cats, {"x", "constant", "kind"});
    });

    Dataset all_missing(std::vector<NumFeature>{{{nan, nan}, NumericType::Continuous}},
                        std::vector<CategoricalFeature>{{{0, 1}}, {{1, 0}}},
                        {"x", "a", "b"},
                        DatasetPolicy::Clean,
                        {});
    MIXDEX_CHECK(all_missing.empty() && all_missing.n_cols() == 3);
    MIXDEX_CHECK(all_missing.preprocess_report().rows_dropped_missing == 2);
    MIXDEX_CHECK(all_missing.col_cat_span(1).empty());
    MIXDEX_CHECK(all_missing.categories_size(1) == 0);
    all_missing.validate();
}

void check_keep_constants_policy() {
    const std::vector<NumFeature> numeric{{{0, 2}, NumericType::Continuous}};
    const std::vector<CategoricalFeature> constant{{{0, 0}}};
    const std::vector<std::string> names{"number", "prepared"};
    const Dataset data(numeric, constant, names, DatasetPolicy::KeepConstants);
    data.validate();
    MIXDEX_CHECK(data.keeps_constant_columns() && data.n_cat() == 1);
    MIXDEX_CHECK(data.categories_size(0) == 1 && data.preprocess_report().empty());

    auto scaled = Scaler::fit(data).transform(data);
    auto moved = std::move(scaled);
    moved.validate();
    MIXDEX_CHECK(moved.keeps_constant_columns() && moved.n_cat() == 1);
    MIXDEX_CHECK(!scaled.keeps_constant_columns());

    check_throws<std::invalid_argument>([&] {
        Dataset(numeric, constant, names);
    });
    check_throws<std::invalid_argument>([&] {
        Dataset(numeric, {{{0, -1}}}, names, DatasetPolicy::KeepConstants);
    });
    check_throws<std::invalid_argument>([&] {
        Dataset({}, constant, {"duplicate"}, DatasetPolicy::KeepConstants);
    });
}

Dataset numeric(std::vector<double> values) {
    const auto rows = values.size();
    return Dataset(std::move(values),
                   {},
                   rows,
                   1,
                   0,
                   {FeatureType::Numeric},
                   {NumericType::Continuous},
                   {"x"});
}

void check_index_after_assignment(SearchMethod method) {
    auto data = numeric({0, 1, 10, 11});
    const auto replacement = numeric({2, 3, 0, 1});
    const std::array<double, 1> number{0};
    const RowView query{number, {}};
    const Index index(data, method, 1);

    auto copy = data;
    const Index copy_index(copy, method, 1);
    copy.set_weights({2});
    check_throws_containing<std::logic_error>(
        [&] {
            copy_index.check_fresh();
        },
        "rebuild the index");
    const Dataset& self = data;
    data = self;
    Dataset& moving_self = data;
    data = std::move(moving_self);
    MIXDEX_CHECK(index.search().knn(query, 1).front() == std::pair{0, 0.0});

#ifndef MIXDEX_TEST_TSAN
    mixdex::test::check_allocation_failure(0, [&] {
        data = replacement;
    });
    MIXDEX_CHECK(index.search().knn(query, 1).front() == std::pair{0, 0.0});
#endif

    data = replacement;
    check_throws_containing<std::logic_error>(
        [&] {
            index.search();
        },
        "rebuild the index");
    check_throws_containing<std::logic_error>(
        [&] {
            index.shared();
        },
        "rebuild the index");
    const Index rebuilt(data, method, 1);
    MIXDEX_CHECK(rebuilt.search().knn(query, 1).front() == std::pair{2, 0.0});

    auto moved = std::move(data);
    check_throws_containing<std::logic_error>(
        [&] {
            rebuilt.check_fresh();
        },
        "rebuild the index");
    data.validate();
    data = numeric({5, 6});
    const Index moved_index(moved, method, 1);
    const Index restore_index(data, method, 1);
    data = std::move(moved);
    check_throws_containing<std::logic_error>(
        [&] {
            moved_index.check_fresh();
        },
        "rebuild the index");
    check_throws_containing<std::logic_error>(
        [&] {
            restore_index.check_fresh();
        },
        "rebuild the index");
    moved.validate();
    MIXDEX_CHECK(Index(data, method, 1).search().knn(query, 1).front() == std::pair{2, 0.0});
}

void check_index_after_metadata_change(SearchMethod method) {
    Dataset data(std::vector<NumFeature>{{{0, 1}, NumericType::Continuous}},
                 std::vector<CategoricalFeature>{{{0, 1}}},
                 {"x", "set"});
    data.set_weights({1, 2});
    data.set_category_sets(0, {{1, 2}, {3}});
    const Index index(data, method, 1);
    data.set_weights({1, 2});
    data.set_category_sets(0, {{2, 1}, {3}});
    check_throws<std::invalid_argument>([&] {
        data.set_weights({0, 0});
    });
    check_throws<std::invalid_argument>([&] {
        data.set_category_sets(0, {{1, 2}, {1, 2}});
    });
    index.check_fresh();

    data.set_category_sets(0, {{1, 2}, {4}});
    check_throws_containing<std::logic_error>(
        [&] {
            index.check_fresh();
        },
        "rebuild the index");
    const Index rebuilt(data, method, 1);
    data.set_weights({2, 0});
    check_throws_containing<std::logic_error>(
        [&] {
            rebuilt.check_fresh();
        },
        "rebuild the index");
}

void check_revision_guard() {
    static_assert(!std::is_constructible_v<DatasetRevision, Dataset&&>);
    Dataset data(std::vector<NumFeature>{{{1, 2, 3}}}, {}, {"x"});
    const DatasetRevision original(data);
    auto copy = data;
    const DatasetRevision independent(copy);
    const auto second = original;
    MIXDEX_CHECK(&original.dataset() == &data);
    original.require_current("fresh");
    data.set_weights({2.0});
    check_throws<std::logic_error>(
        [&] {
            second.require_current("stale");
        },
        "stale");
    independent.require_current("copy");
    const DatasetRevision refreshed(data);
    data.set_weights({2.0});
    refreshed.require_current("unchanged");
}

void check_index_revisions() {
    for (auto method : {SearchMethod::BallTree, SearchMethod::BruteForce})
    {
        check_index_after_assignment(method);
        check_index_after_metadata_change(method);
    }
}

}  // namespace

int main() {
    check_empty_constructors();
    check_invalid_policies();
    check_malformed_empty_inputs();
    check_nonempty_policies();
    check_keep_constants_policy();
    check_revision_guard();
    check_index_revisions();
    return 0;
}
