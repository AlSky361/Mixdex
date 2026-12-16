/// @file test_weights.cpp

#include <limits>
#include <stdexcept>
#include <vector>

#include "mixdex/distance.hpp"
#include "mixdex/index/ball_tree/ball_tree.hpp"
#include "mixdex/types.hpp"
#include "test_check.hpp"

namespace {

using namespace mixdex;
using mixdex::test::check_throws;

Dataset make_dataset() {
    return Dataset({0, 10, 0, 20, 1, 30},
                   {0, 3, 0, 4, 1, 5},
                   3,
                   2,
                   2,
                   {FeatureType::Numeric,
                    FeatureType::Numeric,
                    FeatureType::Categorical,
                    FeatureType::Categorical},
                   {NumericType::Continuous, NumericType::Discrete},
                   {"n0", "n1", "c0", "c1"});
}

void check_invalid_weights() {
    for (const auto& weights : std::vector<std::vector<double>>{
             {-1, 1, 1, 1},
             {0, 0, 0, 0},
             {1, 2},
             {std::numeric_limits<double>::quiet_NaN(), 1, 1, 1},
             {std::numeric_limits<double>::infinity(), 1, 1, 1},
             {std::numeric_limits<double>::max(), std::numeric_limits<double>::max(), 1, 1}
         })
    {
        auto d = make_dataset();
        check_throws<std::invalid_argument>([&] {
            d.set_weights(weights);
        });
        MIXDEX_CHECK(d.n_cols() == 4 && d.n_rows() == 3 && !d.has_weights());
    }
}

void check_zero_weight_projection() {
    auto d = make_dataset();
    d.set_weights({2, 0, 3, -0.0});
    MIXDEX_CHECK(d.n_num() == 1 && d.n_cat() == 1 && d.n_rows() == 2);
    MIXDEX_CHECK(d.num_data() == std::vector<double>({0, 1}) &&
                 d.cat_data() == std::vector<Code>({0, 1}));
    MIXDEX_CHECK(d.feat_name(0) == "n0" && d.feat_name(1) == "c0" && d.categories_size(0) == 2);
    MIXDEX_CHECK(d.weight(0) == 2 && d.weight(1) == 3 && d.inv_weights_sum() == .2);
    MIXDEX_CHECK(d.preprocess_report().rows_dropped_duplicate == 1);
    MIXDEX_CHECK(d.preprocess_report().columns_dropped_zero_weight_idx == std::vector<int>({1, 3}));
    d.validate();
    MIXDEX_CHECK(distance(d, 0, 1) == 1.0);
    BallTree tree(d, 1);
    MIXDEX_CHECK(tree.knn(0, 1).at(0).first == 1);
    d.set_weights({0, 4});
    MIXDEX_CHECK(d.n_num() == 0 && d.n_cat() == 1 && d.weight(0) == 4);
    d.validate();
}

void check_numeric_only_projection() {
    auto data = make_dataset();
    data.set_weights({0, 5, 0, 0});
    MIXDEX_CHECK(data.n_num() == 1 && data.n_cat() == 0 &&
                 data.num_type(0) == NumericType::Discrete);
    MIXDEX_CHECK(data.num_data() == std::vector<double>({10, 20, 30}));
    data.validate();
    MIXDEX_CHECK(!data.preprocess_report().empty());
}

}  // namespace

int main() {
    check_invalid_weights();
    check_zero_weight_projection();
    check_numeric_only_projection();
    return 0;
}
