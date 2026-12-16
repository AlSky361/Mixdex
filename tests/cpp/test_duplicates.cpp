/// @file test_duplicates.cpp

// Reject exact duplicate coordinates, including signed zeros, in any row order.
// Nearby rows and numeric matches with different categories remain distinct.
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mixdex/types.hpp"
#include "test_check.hpp"

using namespace mixdex;

namespace {

using mixdex::test::check_throws_containing;

Dataset make_dataset(std::vector<double> num,
                     std::vector<Code> cat,
                     std::size_t n,
                     std::size_t n_num,
                     std::size_t n_cat) {
    std::vector<FeatureType> ft(n_num, FeatureType::Numeric);
    for (std::size_t i = 0; i < n_cat; ++i)
    {
        ft.push_back(FeatureType::Categorical);
    }
    std::vector<NumericType> nt(n_num, NumericType::Continuous);
    std::vector<std::string> names;
    for (std::size_t i = 0; i < n_num + n_cat; ++i)
    {
        names.push_back("f" + std::to_string(i));
    }
    return Dataset(std::move(num),
                   std::move(cat),
                   n,
                   n_num,
                   n_cat,
                   std::move(ft),
                   std::move(nt),
                   std::move(names));
}

void check_numeric_duplicates() {
    // Exact numeric duplicate.
    check_throws_containing<std::invalid_argument>(
        [] {
            make_dataset({1.0, 2.0, 1.0, 2.0}, {}, 2, 2, 0);
        },
        "duplicate objects");

    // Nearby rows are distinct; keep the second feature nonconstant.
    MIXDEX_CHECK(
        make_dataset({1000.0, 2000.0, 1000.0 + 1000.0 * 1e-12, 2001.0}, {}, 2, 2, 0).n_rows() == 2);
    MIXDEX_CHECK(make_dataset({1.0, 2.0, std::nextafter(1.0, 2.0), 2.1}, {}, 2, 2, 0).n_rows() ==
                 2);

    // Signed zeros are equal and must hash identically.
    check_throws_containing<std::invalid_argument>(
        [] {
            make_dataset({0.0, 5.0, -0.0, 5.0}, {}, 2, 2, 0);
        },
        "duplicate objects");

    // Distinct rows must remain distinct.
    MIXDEX_CHECK(make_dataset({1.0, 2.0, 1.5, 2.5}, {}, 2, 2, 0).n_rows() == 2);
}

void check_categorical_duplicates() {
    // Exact category codes determine equality; keep the control feature nonconstant.
    check_throws_containing<std::invalid_argument>(
        [] {
            make_dataset({}, {5, 7, 5, 7}, 2, 0, 2);
        },
        "duplicate objects");
    MIXDEX_CHECK(make_dataset({}, {5, 7, 6, 8}, 2, 0, 2).n_rows() == 2);
}

void check_mixed_duplicates() {
    // Matching numeric values with different categories are distinct.
    // The third row keeps the numeric feature nonconstant.
    MIXDEX_CHECK(make_dataset({1.0, 9.0, 1.0, 9.5, 2.0, 9.0}, {3, 4, 3}, 3, 2, 1).n_rows() == 3);
    // Matching numeric and categorical values are duplicates.
    check_throws_containing<std::invalid_argument>(
        [] {
            make_dataset({1.0, 9.0, 1.0, 9.0, 2.0, 9.5}, {3, 3, 3}, 3, 2, 1);
        },
        "duplicate objects");
}

void check_non_adjacent_duplicates() {
    // Detect duplicates separated in original row order.
    check_throws_containing<std::invalid_argument>(
        [] {
            make_dataset({5.0, 1.0, 5.0}, {}, 3, 1, 0);
        },
        "duplicate objects");

    // Three distinct rows must not trigger duplicate detection.
    MIXDEX_CHECK(make_dataset({1.0, 2.0, 3.0}, {}, 3, 1, 0).n_rows() == 3);

    // A single matching coordinate does not make duplicate rows.
    // The third row prevents constant-column rejection.
    MIXDEX_CHECK(make_dataset({1.0, 2.0, 1.0, 3.0, 5.0, 6.0}, {}, 3, 2, 0).n_rows() == 3);
    MIXDEX_CHECK(make_dataset({1.0, 2.0, 7.0, 2.0, 5.0, 6.0}, {}, 3, 2, 0).n_rows() == 3);
}

void check_large_input_duplicate() {
    // Find a duplicate at the end of a large unique input.
    check_throws_containing<std::invalid_argument>(
        [] {
            std::vector<double> v;
            for (int i = 0; i < 5000; ++i)
            {
                v.push_back(i * 0.5);
                v.push_back(i % 7);
            }
            v.push_back(1234 * 0.5);
            v.push_back(1234 % 7);
            make_dataset(std::move(v), {}, 5001, 2, 0);
        },
        "duplicate objects");
}

}  // namespace

int main() {
    check_numeric_duplicates();
    check_categorical_duplicates();
    check_mixed_duplicates();
    check_non_adjacent_duplicates();
    check_large_input_duplicate();
    return 0;
}
