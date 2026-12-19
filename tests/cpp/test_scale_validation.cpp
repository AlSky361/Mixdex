/// @file test_scale_validation.cpp

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

#include "mixdex/scale.hpp"
#include "test_check.hpp"

namespace {

using namespace mixdex;
using mixdex::test::check_throws;
using mixdex::test::check_throws_containing;

constexpr double kTinyValue = 1e-20;

void check_invalid_scale_inputs() {
    const std::vector<double> constant{3.0, 3.0};
    check_throws_containing<std::invalid_argument>(
        [&] {
            fit_scale_params(constant, NumericType::Continuous);
        },
        "min == max");

    for (double bad :
         {std::numeric_limits<double>::quiet_NaN(),
          std::numeric_limits<double>::infinity(),
          -std::numeric_limits<double>::infinity()})
    {
        const std::vector<double> values{0.0, bad, 2.0};
        check_throws_containing<std::invalid_argument>(
            [&] {
                fit_scale_params(values, NumericType::Continuous);
            },
            "finite");
        check_throws_containing<std::invalid_argument>(
            [&] {
                scale_feature(values, NumericType::Discrete);
            },
            "finite");
    }
    const std::vector<double> tiny{0.0, kTinyValue};
    check_throws_containing<std::invalid_argument>(
        [&] {
            fit_scale_params(tiny, static_cast<NumericType>(-1));
        },
        "unknown numeric type");
}

void check_scale_widths() {
    // Small absolute values alone do not imply degeneracy.
    const std::vector<double> tiny{0.0, kTinyValue};
    const auto p = fit_scale_params(tiny, NumericType::Continuous);
    MIXDEX_CHECK(p.scale > 0.0 && std::isfinite(p.scale));
    MIXDEX_CHECK(p.level == ScaleLevel::Iqr);

    // Fall back to IDR when IQR is zero but IDR is usable.
    std::vector<double> ladder(100, 0.0);
    for (int i = 80; i < 100; ++i)
    {
        ladder[i] = 1.0;
    }
    MIXDEX_CHECK(fit_scale_params(ladder, NumericType::Discrete).level == ScaleLevel::Idr);
}

void check_representable_widths() {
    const std::vector<double> close{1.0, std::nextafter(1.0, 2.0)};
    const auto scaled = scale_feature(close, NumericType::Continuous);
    MIXDEX_CHECK(scaled[1] - scaled[0] == 1.0);

    const double limit = std::numeric_limits<double>::max();
    const double tiny = std::numeric_limits<double>::denorm_min();
    for (const double sign : {-1.0, 1.0})
    {
        std::vector<double> values{
            0, tiny, 2 * tiny, 3 * tiny, 4 * tiny, 5 * tiny, 6 * tiny, 7 * tiny, 8 * tiny, limit
        };
        for (auto& value : values)
        {
            value *= sign;
        }
        MIXDEX_CHECK(fit_scale_params(values, NumericType::Continuous).level == ScaleLevel::Idr);
    }
    // Both endpoints fit at the IQR, but their difference overflows.
    std::vector<double> wide{-1e308};
    for (int i = -9; i <= 9; ++i)
    {
        wide.push_back(i * 0.1);
    }
    wide.push_back(1e308);
    for (auto type : {NumericType::Continuous, NumericType::Discrete})
    {
        MIXDEX_CHECK(fit_scale_params(wide, type).level == ScaleLevel::Idr);
        const auto z = scale_feature(wide, type);
        MIXDEX_CHECK(std::isfinite(z.back() - z.front()));
    }
}

void check_column_fit() {
    const std::vector<NumFeature> columns{
        {{4, 1, 3, 2}, NumericType::Continuous}, {{1, 0, 0, 1}, NumericType::Discrete}
    };
    const Dataset data(columns, {}, {"x", "y"});
    const auto before = data.num_data();
    const auto scaler = Scaler::fit(data);
    MIXDEX_CHECK(data.num_data() == before);
    for (std::size_t k = 0; k < columns.size(); ++k)
    {
        const auto& column = columns[k];
        const auto expected = fit_scale_params(column.array, column.type);
        MIXDEX_CHECK(scaler.medians()[k] == expected.median);
        MIXDEX_CHECK(scaler.scales()[k] == expected.scale);
        MIXDEX_CHECK(scaler.levels()[k] == expected.level);
    }
}

void check_query_dimensions() {
    // A wrapped m * n_num must fail before an empty buffer can be accessed.
    Dataset two_columns({0.0, 0.0, 1.0, 2.0},
                        {},
                        2,
                        2,
                        0,
                        {FeatureType::Numeric, FeatureType::Numeric},
                        {NumericType::Continuous, NumericType::Continuous},
                        {"a", "b"});
    const auto scaler = Scaler::fit(two_columns);
    MIXDEX_CHECK(scaler.transform_rows({}, 0).empty());
    check_throws<std::length_error>(
        [&] {
            scaler.transform_rows({}, std::numeric_limits<std::size_t>::max() / 2 + 1);
        },
        "buffer size overflow");
}

Scaler fit_extreme_scaler() {
    const Dataset training(
        {-1e308, -9.9e307}, {}, 2, 1, 0, {FeatureType::Numeric}, {NumericType::Continuous}, {"x"});
    return Scaler::fit(training);
}

void check_extreme_scaling() {
    const double largest = std::numeric_limits<double>::max();
    check_throws<std::overflow_error>([&] {
        fit_scale_params(std::vector<double>{-largest, largest}, NumericType::Continuous);
    });
    const auto extreme_scaler = fit_extreme_scaler();
    const auto query = extreme_scaler.transform_rows(std::vector<double>{1e308}, 1);
    MIXDEX_CHECK(mixdex::test::close(query[0], 199.5, 1e-10));
    const auto small_scaler = Scaler::fit(Dataset(
        {0.0, kTinyValue}, {}, 2, 1, 0, {FeatureType::Numeric}, {NumericType::Continuous}, {"x"}));
    check_throws<std::overflow_error>([&] {
        small_scaler.transform_rows(std::vector<double>{largest}, 1);
    });
}

void check_empty_dataset_metadata() {
    const auto extreme_scaler = fit_extreme_scaler();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    Dataset cleaned({nan, nan},
                    {0, 1},
                    2,
                    1,
                    1,
                    {FeatureType::Numeric, FeatureType::Categorical},
                    {NumericType::Continuous},
                    {"x", "tags"},
                    DatasetPolicy::Clean,
                    {});
    cleaned.set_category_sets(0, {{0}, {0, 1}});
    cleaned.set_weights({2, 3});
    MIXDEX_CHECK(cleaned.empty() && cleaned.preprocess_report().rows_dropped_missing == 2);
    for (const auto& empty : {extreme_scaler.transform(cleaned), scale(cleaned)})
    {
        MIXDEX_CHECK(empty.n_rows() == 0 && empty.n_num() == 1 && empty.n_cat() == 1);
        MIXDEX_CHECK(empty.feat_name(0) == "x" && empty.feat_name(1) == "tags");
        MIXDEX_CHECK(empty.feat_type(1) == FeatureType::CategoricalSet);
        MIXDEX_CHECK(empty.category_sets() == cleaned.category_sets());
        MIXDEX_CHECK(empty.weight(0) == 2 && empty.weight(1) == 3);
        MIXDEX_CHECK(empty.preprocess_report().rows_dropped_missing == 2);
    }
}

}  // namespace

int main() {
    check_invalid_scale_inputs();
    check_scale_widths();
    check_representable_widths();
    check_column_fit();
    check_query_dimensions();
    check_extreme_scaling();
    check_empty_dataset_metadata();
    return 0;
}
