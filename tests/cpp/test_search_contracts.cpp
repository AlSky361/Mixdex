/// @file test_search_contracts.cpp

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mixdex/algorithms/knn/knn_classifier.hpp"
#include "mixdex/algorithms/outlier/lof.hpp"
#include "mixdex/index/ball_tree/ball_tree.hpp"
#include "mixdex/index/ball_tree/node_categories.hpp"
#include "mixdex/index/index.hpp"
#include "test_check.hpp"

namespace {

using namespace mixdex;
using mixdex::test::check_throws;

void check_oversized_k() {
    constexpr int kMaxRank = std::numeric_limits<int>::max();
    const Dataset data(std::vector<NumFeature>{{{0.0, 1.0, 2.0}}}, {}, {"x"});
    for (auto method : {SearchMethod::BallTree, SearchMethod::BruteForce})
    {
        const Index index(data, method);
        const auto& search = index.search();
        const auto row = data.row(0);
        MIXDEX_CHECK(search.knn(0, kMaxRank) == search.knn(0, 2));
        MIXDEX_CHECK(search.knn(row, kMaxRank) == search.knn(row, 3));
        MIXDEX_CHECK(search.kth_distance(0, kMaxRank) == 2.0);
        MIXDEX_CHECK(search.kth_distance(row, kMaxRank) == 2.0);
    }
}

void check_invalid_query_indices() {
    const Dataset data(std::vector<NumFeature>{{{0.0, 1.0, 2.0}}}, {}, {"x"});
    const Dataset empty;
    for (auto method : {SearchMethod::BallTree, SearchMethod::BruteForce})
    {
        const Index index(data, method);
        const auto& search = index.search();
        for (int row : {kInvalidIdx, data.n_rows()})
        {
            check_throws<std::invalid_argument>([&] {
                search.knn(row, 1);
            });
            check_throws<std::invalid_argument>([&] {
                search.kth_distance(row, 1);
            });
            check_throws<std::invalid_argument>([&] {
                search.radius_query(row, 1.0);
            });
            check_throws<std::invalid_argument>([&] {
                search.has_neighbours_within(row, 1.0, 0);
            });
            std::vector<int> ids;
            check_throws<std::invalid_argument>([&] {
                search.radius_ids(row, 1.0, ids);
            });
        }
        const Index empty_index(empty, method);
        check_throws<std::invalid_argument>([&] {
            empty_index.search().knn(0, 1);
        });
    }
}

void check_empty_tree() {
    const Dataset empty;
    const BallTree tree(empty, 1);
    for (int leaf_size : {0, -1})
    {
        check_throws<std::invalid_argument>([&] {
            BallTree(empty, leaf_size);
        });
    }
    MIXDEX_CHECK(tree.root() == kInvalidIdx);
    MIXDEX_CHECK(tree.knn(RowView{}, 1).empty());
    MIXDEX_CHECK(tree.radius_query(RowView{}, 1.0).empty());
    MIXDEX_CHECK(tree.knn_filtered(RowView{}, 1, {}).empty());
}

void check_default_neighbour_distance() {
    const Dataset leaf({}, {}, 1, 0, 0, {}, {}, {});
    const Dataset empty;
    const BallTree singleton(leaf, 1);
    const BallTree empty_tree(empty, 1);
    const NeighbourSearch& stored = singleton;
    const NeighbourSearch& external = empty_tree;
    stored.NeighbourSearch::check_external_ready();
    MIXDEX_CHECK(stored.NeighbourSearch::kth_distance(0, 1) == 0.0);
    MIXDEX_CHECK(external.NeighbourSearch::kth_distance(RowView{}, 1) == 0.0);
}

void check_query_batches() {
    const Dataset numeric(std::vector<NumFeature>{{{0, 1}}, {{1, 0}}}, {}, {"a", "b"});
    const Dataset categorical({}, std::vector<CategoricalFeature>{{{0, 1}}, {{1, 0}}}, {"a", "b"});
    const Index numeric_index(numeric, SearchMethod::BruteForce);
    const Index categorical_index(categorical, SearchMethod::BruteForce);
    const auto& numeric_search = numeric_index.search();
    const auto& categorical_search = categorical_index.search();
    const auto rows = std::numeric_limits<std::size_t>::max() / 2 + 2;
    check_throws<std::length_error>([&] {
        numeric_search.validate_batch({}, {}, rows);
    });
    check_throws<std::length_error>([&] {
        categorical_search.validate_batch({}, {}, rows);
    });

    std::array<double, 4> num{0, 1, 1, 0};
    const std::array<Code, 4> cat{0, 1, 1, 0};
    numeric_search.validate_batch(num, {}, 2);
    categorical_search.validate_batch({}, cat, 2);
    const auto neighbors = categorical_search.knn_query_batch({}, cat, 2, 1);
    MIXDEX_CHECK(neighbors[0].front() == std::pair{0, 0.0});
    MIXDEX_CHECK(neighbors[1].front() == std::pair{1, 0.0});
    MIXDEX_CHECK(numeric_search.knn_query_batch({}, {}, 0, 1).empty());
    check_throws<std::invalid_argument>([&] {
        categorical_search.validate_batch({}, cat, 1);
    });
    num.back() = std::numeric_limits<double>::quiet_NaN();
    check_throws<std::invalid_argument>([&] {
        numeric_search.validate_batch(num, {}, 2);
    });
}

class LimitedSearch final : public BallTree {
public:
    using BallTree::BallTree;

    std::vector<std::pair<int, double>> knn(int row, int k) const override {
        return BallTree::knn(row, std::min(k, 1));
    }

    std::vector<std::pair<int, double>> knn(const RowView& query, int k) const override {
        return BallTree::knn(query, std::min(k, 1));
    }
};

void check_limited_classifier_search() {
    const Dataset data(std::vector<NumFeature>{{{0.0, 1.0, 2.0, 3.0}}}, {}, {"x"});
    const LimitedSearch search(data, 1);
    const std::array<double, 1> query{0.0};
    MIXDEX_CHECK(knn_predict(search, {2, -1, -1, 3}, query, {}, 1, 2) == std::vector<int>{2});
    MIXDEX_CHECK(knn_predict(search, {-1, 2, -1, 3}, query, {}, 1, 2) ==
                 std::vector<int>{kUnlabeled});
    const std::vector<int> labels{kUnlabeled, kUnlabeled, kUnlabeled, 3};
    MIXDEX_CHECK(knn_classify(search, labels, 1) == labels);
}

class InvalidNeighborSearch final : public BallTree {
public:
    InvalidNeighborSearch(const Dataset& data, bool external, int bad_id) :
        BallTree(data, 1), external_(external), bad_id_(bad_id) {
    }

    std::vector<std::pair<int, double>> knn(int row, int k) const override {
        return external_ ? BallTree::knn(row, k) : invalid();
    }

    std::vector<std::pair<int, double>> knn(const RowView& q, int k) const override {
        return external_ ? invalid() : BallTree::knn(q, k);
    }

private:
    std::vector<std::pair<int, double>> invalid() const {
        return bad_id_ == kInvalidIdx ? std::vector<std::pair<int, double>>{}
                                      : std::vector<std::pair<int, double>>{{bad_id_, 0.0}};
    }

    bool external_;
    int bad_id_;
};

void check_invalid_classifier_neighbors() {
    const Dataset data(std::vector<NumFeature>{{{0.0, 1.0, 2.0}}}, {}, {"x"});
    const std::vector<int> labels{0, kUnlabeled, 1};
    const std::array<double, 1> query{0.0};
    for (int bad_id : {-2, data.n_rows()})
    {
        const InvalidNeighborSearch indexed(data, false, bad_id);
        check_throws<std::invalid_argument>([&] {
            knn_classify(indexed, labels, 1);
        });
        const InvalidNeighborSearch external(data, true, bad_id);
        check_throws<std::invalid_argument>([&] {
            knn_predict(external, labels, query, {}, 1, 1);
        });
    }
}

void check_search_extension_contracts() {
    const Dataset data(std::vector<NumFeature>{{{0.0, 1.0, 2.0}}}, {}, {"x"});
    check_throws<std::invalid_argument>([&] {
        Index index(data, static_cast<SearchMethod>(42));
    });

    for (int bad_id : {kInvalidIdx, -2, data.n_rows()})
    {
        check_throws<std::invalid_argument>([&] {
            LOF model(std::make_shared<InvalidNeighborSearch>(data, false, bad_id), 1);
        });
        LOF model(std::make_shared<InvalidNeighborSearch>(data, true, bad_id), 1);
        const std::array<double, 1> query{0.0};
        check_throws<std::invalid_argument>([&] {
            model.score(query, {}, 1);
        });
    }
}

void check_unknown_member_mask() {
    using Range = NodeCatPresent::SizeRange;
    constexpr std::array<Code, 1> kUnknown{-1};
    MIXDEX_CHECK(Range::member_mask(kUnknown) == Range::kUnrestricted);
}

}  // namespace

int main() {
    check_unknown_member_mask();
    check_invalid_query_indices();
    check_oversized_k();
    check_empty_tree();
    check_default_neighbour_distance();
    check_query_batches();
    check_limited_classifier_search();
    check_invalid_classifier_neighbors();
    check_search_extension_contracts();
    return 0;
}
