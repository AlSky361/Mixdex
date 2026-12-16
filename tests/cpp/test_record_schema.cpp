/// @file test_record_schema.cpp

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "mixdex/distance.hpp"
#include "mixdex/index/ball_tree/ball_tree.hpp"
#include "mixdex/record_schema.hpp"
#include "test_check.hpp"

namespace {

using namespace mixdex;
using mixdex::test::check_throws;
using Labels = std::vector<std::string>;

constexpr double kTolerance = 1e-14;

void check_shared_distances(const PreparedRecords& prepared) {
    const auto path = std::filesystem::path(__FILE__).parent_path().parent_path() / "fixtures" /
                      "record_distances.tsv";
    std::ifstream input(path);
    std::string line;
    MIXDEX_CHECK(std::getline(input, line));
    bool checked = false;
    while (std::getline(input, line))
    {
        std::istringstream row(line);
        std::int64_t hour;
        std::string rank;
        double number;
        std::array<double, 3> expected;
        MIXDEX_CHECK(row >> hour >> rank >> number >> expected[0] >> expected[1] >> expected[2]);
        const auto query = prepared.prepare_query(
            {{"hour", hour},
             {"rank", rank},
             {"number", number},
             {"genre", "a"},
             {"tags", Labels{"new", "x", "x"}}});
        for (int i = 0; i < prepared.dataset().n_rows(); ++i)
        {
            MIXDEX_CHECK(mixdex::test::close(
                distance(prepared.dataset(), query.view(), i), expected.at(i), kTolerance));
        }
        checked = true;
    }
    MIXDEX_CHECK(checked && input.eof());
}

void check_mixed_search() {
    const std::array fields{
        RecordField{"hour", RecordCyclic{8}, 2.0},
        RecordField{"genre", RecordCategory{}, 1.0},
        RecordField{"rank", RecordOrdinal{{"low", "mid", "high"}, {1.0, 3.0}}, 2.0},
        RecordField{"tags", RecordCategorySet{}, 3.0},
        RecordField{"number", RecordNumeric{}, 1.0},
        RecordField{"ignore", RecordNumeric{}, 0.0},
    };
    const std::array rows{
        NamedRecord{
            {"hour", 7}, {"genre", "a"}, {"rank", "low"}, {"tags", Labels{"x"}}, {"number", 0.0}
        },
        NamedRecord{
            {"hour", 1}, {"genre", "b"}, {"rank", "high"}, {"tags", Labels{}}, {"number", 8.0}
        },
        NamedRecord{
            {"hour", 3},
            {"genre", "b"},
            {"rank", "high"},
            {"tags", Labels{"x", "y"}},
            {"number", 20.0}
        },
    };
    const auto prepared = PreparedRecords::fit(fields, rows);
    const auto& data = prepared.dataset();
    const BallTree tree(data, 1);
    MIXDEX_CHECK(data.n_rows() == 3 && data.n_num() == 1 && data.n_cat() == 8);
    MIXDEX_CHECK(data.feat_name(0) == "number[0]");
    MIXDEX_CHECK(data.feat_name(8) == "tags[0]");
    MIXDEX_CHECK(data.feat_type(8) == FeatureType::CategoricalSet);

    check_shared_distances(prepared);

    const double scale =
        fit_scale_params(std::array{0.0, 8.0, 20.0}, NumericType::Continuous).scale;
    const auto query = prepared.prepare_query(
        {{"hour", 0},
         {"genre", "a"},
         {"rank", "mid"},
         {"tags", Labels{"new", "x", "x"}},
         {"number", 4}});
    const auto view = query.view();
    MIXDEX_CHECK(mixdex::test::close(
        distance(data, view, 0), (4.0 / scale + 0.5 + 0.5 + 1.5) / 9.0, kTolerance));
    MIXDEX_CHECK(mixdex::test::close(
        distance(data, view, 1), (4.0 / scale + 0.5 + 1.0 + 1.5 + 3.0) / 9.0, kTolerance));
    MIXDEX_CHECK(mixdex::test::close(
        distance(data, view, 2), (16.0 / scale + 1.5 + 1.0 + 1.5 + 2.0) / 9.0, kTolerance));

    std::vector<std::pair<int, double>> expected;
    for (int j = 0; j < data.n_rows(); ++j)
    {
        expected.emplace_back(j, distance(data, view, j));
    }
    std::ranges::sort(expected, [](const auto& a, const auto& b) {
        return std::pair{a.second, a.first} < std::pair{b.second, b.first};
    });
    MIXDEX_CHECK(tree.knn(view, 3) == expected);
    const auto known = prepared.prepare_query(rows[0]);
    MIXDEX_CHECK(known.view().cat_sets.empty());
    MIXDEX_CHECK(tree.knn(known.view(), 1).front().second == 0.0);
    check_throws<std::invalid_argument>([&] {
        (void)prepared.prepare_query({});
    });
}

void check_cyclic_and_ordinal_geometry() {
    constexpr int kPeriod = 8;
    const std::array cyclic{RecordField{"hour", RecordCyclic{kPeriod}}};
    std::vector<NamedRecord> hours;
    for (int i = 0; i < kPeriod; ++i)
    {
        hours.emplace_back(NamedRecord{{"hour", i}});
    }
    const auto cycle = PreparedRecords::fit(cyclic, hours);
    for (int i = 0; i < kPeriod; ++i)
    {
        for (int j = 0; j < kPeriod; ++j)
        {
            const int delta = std::abs(i - j);
            const auto expected =
                static_cast<double>(std::min(delta, kPeriod - delta)) / (kPeriod / 2);
            MIXDEX_CHECK(distance(cycle.dataset(), i, j) == expected);
        }
    }

    const std::array ordinal{RecordField{"rank", RecordOrdinal{{0, "mid", 2}, {1.0, 3.0}}}};
    const std::array endpoints{NamedRecord{{"rank", 0}}, NamedRecord{{"rank", 2}}};
    const std::array equal_gaps{RecordField{"rank", RecordOrdinal{{0, "mid", 2}, {}}}};
    const auto uniform = PreparedRecords::fit(equal_gaps, endpoints);
    const auto middle = uniform.prepare_query({{"rank", "mid"}});
    MIXDEX_CHECK(distance(uniform.dataset(), middle.view(), 0) == 0.5);
    MIXDEX_CHECK(distance(uniform.dataset(), middle.view(), 1) == 0.5);

    const auto ranks = PreparedRecords::fit(ordinal, endpoints);
    const auto unseen = ranks.prepare_query({{"rank", "mid"}});
    MIXDEX_CHECK(distance(ranks.dataset(), unseen.view(), 0) == 0.25);
    MIXDEX_CHECK(distance(ranks.dataset(), unseen.view(), 1) == 0.75);
    check_throws<std::invalid_argument>([&] {
        (void)ranks.prepare_query({{"rank", "unknown"}});
    });
}

void check_constants_and_rejections() {
    const std::array fields{
        RecordField{"const_num", RecordNumeric{}},
        RecordField{"const_cat", RecordCategory{}},
        RecordField{"const_set", RecordCategorySet{}},
        RecordField{"hour", RecordCyclic{8}},
    };
    const std::array rows{
        NamedRecord{
            {"const_num", 10}, {"const_cat", ""}, {"const_set", Labels{"a", "a"}}, {"hour", 0}
        },
        NamedRecord{{"const_num", 10}, {"const_cat", ""}, {"const_set", Labels{"a"}}, {"hour", 1}},
    };
    const auto prepared = PreparedRecords::fit(fields, rows);
    MIXDEX_CHECK(prepared.dataset().n_cols() == 4);
    const auto opposite = prepared.prepare_query({{"hour", 4}});
    MIXDEX_CHECK(distance(prepared.dataset(), opposite.view(), 0) == 1.0);
    check_throws<std::invalid_argument>([&] {
        (void)prepared.prepare_query({{"hour", 8}});
    });
    check_throws<std::invalid_argument>([&] {
        (void)prepared.prepare_query({{"hour", 2.0}});
    });

    const std::array bad_name{RecordField{"", RecordNumeric{}}};
    const std::array bad_period{RecordField{"hour", RecordCyclic{3}}};
    const std::array bad_ordinal{RecordField{"rank", RecordOrdinal{{1, 1}, {}}}};
    const std::array bad_gap{RecordField{"rank", RecordOrdinal{{1, 2}, {0.0}}}};
    const std::array bad_weight{RecordField{"hour", RecordCyclic{8}, -1.0}};
    const std::array missing{NamedRecord{{"hour", std::monostate{}}}};
    check_throws<std::invalid_argument>([&] {
        (void)PreparedRecords::fit(bad_name, rows);
    });
    check_throws<std::invalid_argument>([&] {
        (void)PreparedRecords::fit(bad_period, rows);
    });
    check_throws<std::invalid_argument>([&] {
        (void)PreparedRecords::fit(bad_ordinal, rows);
    });
    check_throws<std::invalid_argument>([&] {
        (void)PreparedRecords::fit(bad_gap, rows);
    });
    check_throws<std::invalid_argument>([&] {
        (void)PreparedRecords::fit(bad_weight, rows);
    });
    check_throws<std::invalid_argument>([&] {
        (void)PreparedRecords::fit(fields, {});
    });
    check_throws<std::invalid_argument>([&] {
        (void)PreparedRecords::fit(std::span(fields).last<1>(), missing);
    });

    const std::array duplicates{NamedRecord{{"hour", 0}}, NamedRecord{{"hour", 0}}};
    check_throws<std::invalid_argument>([&] {
        (void)PreparedRecords::fit(std::span(fields).last<1>(), duplicates);
    });
}

void check_multiple_set_columns() {
    const std::array fields{
        RecordField{"first", RecordCategorySet{}},
        RecordField{"second", RecordCategorySet{}},
    };
    const std::array rows{
        NamedRecord{{"first", Labels{"a"}}, {"second", Labels{"b"}}},
        NamedRecord{{"first", Labels{"a", "c"}}, {"second", Labels{}}},
    };
    const auto prepared = PreparedRecords::fit(fields, rows);
    const auto query =
        prepared.prepare_query({{"first", Labels{"a"}}, {"second", Labels{"b", "new"}}});
    MIXDEX_CHECK(query.view().cat_sets.size() == 2);
    MIXDEX_CHECK(distance(prepared.dataset(), query.view(), 0) == 0.25);
    MIXDEX_CHECK(distance(prepared.dataset(), query.view(), 1) == 0.75);
    check_throws<std::invalid_argument>([&] {
        (void)prepared.prepare_query({{"first", "a"}, {"second", Labels{}}});
    });
}

void check_schema_limits() {
    const std::array rows{
        NamedRecord{{"n", 1.0}, {"hour", 0}}, NamedRecord{{"n", 2.0}, {"hour", 1}}
    };
    const auto rejects = [&](const RecordField& field) {
        check_throws<std::invalid_argument>([&] {
            (void)PreparedRecords::fit(std::array{field}, rows);
        });
    };
    constexpr auto kInfinity = std::numeric_limits<double>::infinity();
    const std::array repeated{RecordField{"n", RecordNumeric{}}, RecordField{"n", RecordNumeric{}}};
    check_throws<std::invalid_argument>([&] {
        (void)PreparedRecords::fit(repeated, rows);
    });
    rejects({"n", RecordNumeric{}, kInfinity});
    rejects({"hour", RecordCyclic{1}});
    rejects({"hour", RecordOrdinal{{0, 1, 2}, {1.0}}});
    rejects({"hour", RecordOrdinal{{0, 1}, {kInfinity}}});

    constexpr auto kMaxWidth = std::numeric_limits<Idx>::max();
    const std::array combined{
        RecordField{"n", RecordNumeric{NumericType::Discrete}},
        RecordField{"hour", RecordCyclic{2LL * kMaxWidth}},
    };
    check_throws<std::length_error>([&] {
        (void)PreparedRecords::fit(combined, rows);
    });
}

void check_numeric_limits() {
    const auto tiny = std::numeric_limits<double>::denorm_min();
    const auto huge = std::numeric_limits<double>::max();
    const std::array row{NamedRecord{{"n", 1.0}, {"hour", 1}}};
    const std::array wrong_number{NamedRecord{{"n", "A"}}};
    const std::array nonfinite{NamedRecord{{"n", std::numeric_limits<double>::infinity()}}};
    const std::array numeric{RecordField{"n", RecordNumeric{}}};
    const std::array wrong_type{RecordField{"n", RecordNumeric{static_cast<NumericType>(-1)}}};
    const std::array zero{RecordField{"n", RecordNumeric{}, 0.0}};
    const std::array early_limit{
        RecordField{"hour", RecordCyclic{2 * (std::int64_t{1} + std::numeric_limits<Idx>::max())}},
    };
    const std::array too_small{RecordField{"n", RecordNumeric{}, tiny}};
    const std::array expanded_underflow{
        RecordField{"n", RecordNumeric{}, 1.0},
        RecordField{"hour", RecordCyclic{8}, tiny},
    };
    const std::array sum_overflow{
        RecordField{"n", RecordNumeric{}, huge},
        RecordField{"hour", RecordCyclic{8}, huge},
    };
    check_throws<std::invalid_argument>([&] {
        (void)PreparedRecords::fit(numeric, wrong_number);
    });
    check_throws<std::invalid_argument>([&] {
        (void)PreparedRecords::fit(numeric, nonfinite);
    });
    check_throws<std::invalid_argument>([&] {
        (void)PreparedRecords::fit(wrong_type, row);
    });
    check_throws<std::invalid_argument>([&] {
        (void)PreparedRecords::fit(zero, row);
    });
    check_throws<std::length_error>([&] {
        (void)PreparedRecords::fit(early_limit, row);
    });
    check_throws<std::invalid_argument>([&] {
        (void)PreparedRecords::fit(too_small, row);
    });
    check_throws<std::invalid_argument>([&] {
        (void)PreparedRecords::fit(expanded_underflow, row);
    });
    check_throws<std::invalid_argument>([&] {
        (void)PreparedRecords::fit(sum_overflow, row);
    });

    const auto uninformative = PreparedRecords::fit(numeric, row);
    MIXDEX_CHECK(uninformative.dataset().n_rows() == 1 && uninformative.dataset().n_cols() == 0);
    const auto query = uninformative.prepare_query({});
    MIXDEX_CHECK(distance(uninformative.dataset(), query.view(), 0) == 0.0);
}

}  // namespace

int main() {
    check_mixed_search();
    check_cyclic_and_ordinal_geometry();
    check_constants_and_rejections();
    check_multiple_set_columns();
    check_schema_limits();
    check_numeric_limits();
    return 0;
}
