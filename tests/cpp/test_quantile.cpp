/// @file test_quantile.cpp

// Check definitions, invalid input and agreement of both quantile paths.
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mixdex/quantile.hpp"
#include "test_check.hpp"

namespace {

using namespace mixdex;
using mixdex::test::check_throws;

constexpr std::array kMethods{QuantileMethod::InvertedCDF, QuantileMethod::MedianUnbiased};

bool same_bits(double a, double b) {
    return std::memcmp(&a, &b, sizeof(double)) == 0;
}

bool same_values(const std::vector<double>& a, const std::vector<double>& b) {
    return std::ranges::equal(a, b, same_bits);
}

static_assert(method_for(NumericType::Discrete) == QuantileMethod::InvertedCDF);
static_assert(method_for(NumericType::Continuous) == QuantileMethod::MedianUnbiased);

void check_values(const std::vector<double>& sorted,
                  const std::vector<double>& ps,
                  QuantileMethod method,
                  const std::vector<double>& expected,
                  double tolerance = 0.0) {
    const auto result = quantiles(sorted, ps, method);
    auto work = sorted;
    std::reverse(work.begin(), work.end());
    MIXDEX_CHECK(result.size() == expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i)
    {
        MIXDEX_CHECK(std::isfinite(result[i]));
        MIXDEX_CHECK(mixdex::test::close(result[i], expected[i], tolerance));
    }
    const auto selected = quantiles_select(work, ps, method);
    MIXDEX_CHECK(same_values(selected, result));
}

void check_discrete_boundaries() {
    // Type 1 jumps at the next representable probability above a rank boundary.
    for (const auto& [n, rank] : {std::pair{3, 1}, std::pair{10, 1}, std::pair{50, 7}})
    {
        std::vector<double> sorted(static_cast<std::size_t>(n));
        std::iota(sorted.begin(), sorted.end(), 1.0);
        const double boundary = static_cast<double>(rank) / n;
        check_values(sorted,
                     {std::nextafter(boundary, 0.0), boundary, std::nextafter(boundary, 1.0)},
                     QuantileMethod::InvertedCDF,
                     {static_cast<double>(rank), static_cast<double>(rank), rank + 1.0});
    }
}

void check_interpolation() {
    check_values({0.0, 6.0, 12.0, 18.0},
                 {0.75, 0.25, 0.5, 0.25},
                 QuantileMethod::MedianUnbiased,
                 {15.5, 2.5, 9.0, 2.5},
                 1e-14);
}

void check_extreme_values() {
    const double tiny = std::numeric_limits<double>::denorm_min();
    const double largest = std::numeric_limits<double>::max();
    for (const auto method : kMethods)
    {
        for (const double constant : {tiny, -tiny, largest, -largest})
        {
            check_values({constant, constant},
                         {0.0, 0.25, 0.5, 0.75, 1.0},
                         method,
                         std::vector<double>(5, constant));
        }
        check_values({tiny, 2.0 * tiny}, {0.0, 1.0}, method, {tiny, 2.0 * tiny});
    }
    check_values({-largest, largest},
                 {0.0, 0.5, 1.0},
                 QuantileMethod::MedianUnbiased,
                 {-largest, 0.0, largest});
}

void check_directed_rounding() {
    const auto check_bound = [](double high, double probability) {
        const double low = std::nextafter(high, 0.0);
        const auto result =
            quantiles(std::vector{low, high}, {probability}, QuantileMethod::MedianUnbiased);
        MIXDEX_CHECK(result.size() == 1 && std::isfinite(result[0]));
        MIXDEX_CHECK(low <= result[0] && result[0] <= high);
    };

    const int original = std::fegetround();
    MIXDEX_CHECK(original != -1);

    // Direct rounding can move a weighted sum outside adjacent endpoints.
    MIXDEX_CHECK(std::fesetround(FE_UPWARD) == 0);
    constexpr double kAboveInterval = 0x1.3333333333334p-1;
    check_bound(1.5, kAboveInterval);
    check_bound(std::numeric_limits<double>::max(), kAboveInterval);

    MIXDEX_CHECK(std::fesetround(FE_DOWNWARD) == 0);
    constexpr double kBelowInterval = 0x1.0fb7e90ff9724p-1;
    check_bound(1.75, kBelowInterval);

    MIXDEX_CHECK(std::fesetround(original) == 0);
}

void check_empty_inputs() {
    for (const auto method : kMethods)
    {
        MIXDEX_CHECK(quantiles({}, {}, method).empty());
        MIXDEX_CHECK(quantiles_select({}, {}, method).empty());
    }
    check_throws<std::invalid_argument>([] {
        quantiles_select({}, {0.5}, QuantileMethod::MedianUnbiased);
    });
}

void check_rejected_selection(std::vector<double> work, const std::vector<double>& ps) {
    const auto before = work;
    check_throws<std::invalid_argument>([&] {
        quantiles_select(work, ps, QuantileMethod::MedianUnbiased);
    });
    MIXDEX_CHECK(same_values(work, before));
}

void check_invalid_values() {
    const double infinite = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (const double value : {nan, infinite, -infinite})
    {
        check_rejected_selection({3.0, value, 1.0}, {});
        check_rejected_selection({3.0, value, 1.0}, {0.5});
    }
    for (const auto& sorted :
         {std::vector<double>{-infinite, 2.0}, std::vector<double>{0.0, infinite}})
    {
        check_throws<std::invalid_argument>([&] {
            quantiles(sorted, {0.5}, QuantileMethod::MedianUnbiased);
        });
    }
    for (const double probability : {-0.1, 1.1, nan})
    {
        check_rejected_selection({3.0, 1.0, 2.0}, {0.5, probability});
    }
}

void check_rejected_request(double probability, QuantileMethod method) {
    std::vector<double> sorted{1, 2, 3};
    check_throws<std::invalid_argument>([&] {
        quantiles(sorted, {probability}, method);
    });
    check_throws<std::invalid_argument>([&] {
        quantiles_select(sorted, {probability}, method);
    });
}

void check_invalid_arguments() {
    check_throws<std::invalid_argument>([] {
        method_for(static_cast<NumericType>(-1));
    });
    for (const double probability :
         {std::numeric_limits<double>::quiet_NaN(),
          std::numeric_limits<double>::infinity(),
          -0.1,
          1.1})
    {
        check_rejected_request(probability, QuantileMethod::MedianUnbiased);
    }
    check_rejected_request(0.5, static_cast<QuantileMethod>(-1));
}

enum class SampleKind {
    Real,
    Repeated,
    Constant
};

void check_selection_sample(std::mt19937& rng,
                            int n,
                            SampleKind kind,
                            const std::vector<double>& ps,
                            QuantileMethod method) {
    std::vector<double> work(static_cast<std::size_t>(n), 7.0);
    if (kind == SampleKind::Real)
    {
        std::uniform_real_distribution<double> real(-5.0, 5.0);
        std::generate(work.begin(), work.end(), [&] {
            return real(rng);
        });
    }
    else if (kind == SampleKind::Repeated)
    {
        std::uniform_int_distribution<int> few(0, 3);
        std::generate(work.begin(), work.end(), [&] {
            return few(rng);
        });
    }

    auto sorted = work;
    std::sort(sorted.begin(), sorted.end());
    const auto expected = quantiles(sorted, ps, method);
    const auto actual = quantiles_select(work, ps, method);
    MIXDEX_CHECK(same_values(actual, expected));
}

void check_selection_agreement() {
    std::mt19937 rng(5);
    const std::vector<double> ps = {
        0.25, 0.5, 0.75, 0.0, 1.0, 1e-12, 1.0 - 1e-12, 0.9, 0.1, 0.5, 0.333, 0.6667
    };
    for (const auto method : kMethods)
    {
        for (int n = 1; n <= 80; ++n)
        {
            for (const auto kind : {SampleKind::Real, SampleKind::Repeated, SampleKind::Constant})
            {
                check_selection_sample(rng, n, kind, ps, method);
            }
        }
    }
}

}  // namespace

int main() {
    check_discrete_boundaries();
    check_interpolation();
    check_extreme_values();
    check_directed_rounding();
    check_empty_inputs();
    check_invalid_values();
    check_invalid_arguments();
    check_selection_agreement();
    return 0;
}
