/// @file test_parallel_algorithms.cpp

// Compare indexed algorithms at one and four threads, including TSan coverage.
// Exercise DBSCAN, kNN, LOF, scaling, HDBSCAN and Approximate graph construction.
#include <array>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "mixdex/algorithms/dbscan/dbscan.hpp"
#include "mixdex/algorithms/hdbscan/hdbscan.hpp"
#include "mixdex/algorithms/knn/knn_classifier.hpp"
#include "mixdex/algorithms/outlier/lof.hpp"
#include "mixdex/index/index.hpp"
#include "mixdex/scale.hpp"
#include "mixdex/synthetic/synthetic.hpp"
#include "mixdex/types.hpp"
#include "mixdex/utils/constants.hpp"
#include "test_check.hpp"
#include "test_threads.hpp"

using namespace mixdex;
using mixdex::test::check_throws_containing;

namespace {

Dataset make_data(std::uint64_t seed, double p_cat) {
    SyntheticParams p;
    p.n = 400;
    p.d_num = 4;
    p.n_clusters = 3;
    p.separation = 3.0;
    p.p_cat = p_cat;
    p.cardinality = 4;
    p.seed = seed;
    return make_synthetic(p).dataset;
}

struct Outputs {
    std::vector<int> dbscan_labels, classify, predict;
    std::vector<double> lof, lof_new;
    HDBSCANResult hd_exact, hd_approx, hd_brute;
    Dataset scaled;
};

Outputs run_all(const Dataset& data) {
    Outputs o;
    o.dbscan_labels = dbscan(data, 0.25, 5);

    std::vector<int> labels(static_cast<std::size_t>(data.n_rows()), kUnlabeled);
    for (int i = 0; i < data.n_rows(); i += 3)
    {
        labels[static_cast<std::size_t>(i)] = i % 3;
    }
    o.classify = knn_classify(data, labels, 5, true);

    // Reuse input rows as external queries to exercise knn_predict.
    const int m = 40;
    std::vector<double> num;
    std::vector<int> cat;
    for (int i = 0; i < m; ++i)
    {
        for (double v : data.row_num_span(i))
        {
            num.push_back(v + 0.01);
        }
        for (int v : data.row_cat_span(i))
        {
            cat.push_back(v);
        }
    }
    o.predict = knn_predict(data, labels, num, cat, static_cast<std::size_t>(m), 5, true);

    LOF lof(data, 10);
    o.lof = lof.scores();
    o.lof_new = lof.score(num, cat, static_cast<std::size_t>(m));

    o.hd_exact = hdbscan(data, 5, 10, HDBSCANMode::Exact, SearchMethod::BallTree);
    o.hd_approx = hdbscan(data,
                          5,
                          10,
                          HDBSCANMode::Approximate,
                          SearchMethod::BallTree,
                          constants::kDefaultLeafSize,
                          /*k_opt=*/15);
    o.hd_brute = hdbscan(data,
                         5,
                         10,
                         HDBSCANMode::Approximate,
                         SearchMethod::BruteForce,
                         constants::kDefaultLeafSize,
                         /*k_opt=*/15);

    o.scaled = scale(data);
    return o;
}

bool same(const HDBSCANResult& a, const HDBSCANResult& b) {
    return a.labels == b.labels && a.outlier_scores == b.outlier_scores &&
           a.cluster_stabilities.size() == b.cluster_stabilities.size();
}

void check_lof_after_replacement() {
    Dataset data(std::vector<NumFeature>{{{0, 1, 2, 8}, NumericType::Continuous}}, {}, {"x"});
    const Index index(data);
    const LOF lof(index.shared(), 2);
    const auto training_scores = lof.scores();
    const std::array<double, 1> query{5};
    MIXDEX_CHECK(lof.score(query, {}, 1).size() == 1);

    data = Dataset(std::vector<NumFeature>{{{0, 2, 3, 10}, NumericType::Continuous}}, {}, {"x"});
    check_throws_containing<std::logic_error>(
        [&] {
            lof.score(query, {}, 1);
        },
        "refit the model");
    MIXDEX_CHECK(lof.scores() == training_scores);
    MIXDEX_CHECK(LOF(data, 2).score(query, {}, 1).size() == 1);
}

void check_parallel_outputs(const Dataset& data) {
    mixdex::test::set_threads(1);
    const Outputs a = run_all(data);
    mixdex::test::set_threads(4);
    const Outputs b = run_all(data);

    MIXDEX_CHECK(a.dbscan_labels == b.dbscan_labels);
    MIXDEX_CHECK(a.classify == b.classify);
    MIXDEX_CHECK(a.predict == b.predict);
    MIXDEX_CHECK(a.lof == b.lof);
    MIXDEX_CHECK(a.lof_new == b.lof_new);
    MIXDEX_CHECK(same(a.hd_exact, b.hd_exact));
    MIXDEX_CHECK(same(a.hd_approx, b.hd_approx));
    MIXDEX_CHECK(same(a.hd_brute, b.hd_brute));
    MIXDEX_CHECK(a.scaled.n_rows() == b.scaled.n_rows());
    for (int i = 0; i < a.scaled.n_rows(); ++i)
    {
        const auto ra = a.scaled.row_num_span(i), rb = b.scaled.row_num_span(i);
        for (std::size_t k = 0; k < ra.size(); ++k)
        {
            MIXDEX_CHECK(ra[k] == rb[k]);
        }
    }
}

void check_parallel_cases() {
    for (std::uint64_t seed : {1ull, 2ull})
    {
        for (double p_cat : {0.0, 0.5})
        {
            check_parallel_outputs(make_data(seed, p_cat));
        }
    }
}

}  // namespace

int main() {
    check_lof_after_replacement();
    check_parallel_cases();
    return 0;
}
