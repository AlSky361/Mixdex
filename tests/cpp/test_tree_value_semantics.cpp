/// @file test_tree_value_semantics.cpp

#include <array>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "mixdex/algorithms/outlier/lof.hpp"
#include "mixdex/index/ball_tree/ball_tree.hpp"
#include "mixdex/index/brute_force/brute_force.hpp"
#include "mixdex/index/index.hpp"
#include "mixdex/utils/fm_heap.hpp"
#include "mixdex/utils/graph.hpp"
#include "test_check.hpp"

namespace {
using namespace mixdex;
using mixdex::test::check_throws;

template <class Borrower, class... Args>
constexpr bool kBorrowsLvalues = std::is_constructible_v<Borrower, Dataset&, Args...> &&
                                 std::is_constructible_v<Borrower, const Dataset&, Args...> &&
                                 !std::is_constructible_v<Borrower, Dataset&&, Args...> &&
                                 !std::is_constructible_v<Borrower, const Dataset&&, Args...>;

using Metric = double (*)(int, int);
static_assert(kBorrowsLvalues<Index>);
static_assert(kBorrowsLvalues<BallTree, int>);
static_assert(kBorrowsLvalues<BallTree, int, BallTree::Summaries>);
static_assert(kBorrowsLvalues<BruteForceSearch<Metric>, Metric>);
static_assert(kBorrowsLvalues<LOF, int>);

template <class Data>
concept CanMakeSearch =
    requires(Data&& data) { make_search(std::forward<Data>(data), SearchMethod::BallTree, 1); };

template <class Data>
concept CanMakeMreachSearch = requires(Data&& data) {
    make_mreach_search(std::forward<Data>(data), SearchMethod::BallTree, 1);
};

static_assert(CanMakeSearch<Dataset&> && CanMakeSearch<const Dataset&>);
static_assert(!CanMakeSearch<Dataset> && !CanMakeSearch<const Dataset>);
static_assert(CanMakeMreachSearch<Dataset&> && CanMakeMreachSearch<const Dataset&>);
static_assert(!CanMakeMreachSearch<Dataset> && !CanMakeMreachSearch<const Dataset>);

mixdex::BallTree copied_tree(const mixdex::Dataset& data) {
    mixdex::BallTree original(data, 2);
    original.set_core_dist({0.2, 0.3, 0.4});
    auto copy = original;
    return copy;
}

template <class T>
void self_move(T& target) {
    auto* alias = &target;
    target = std::move(*alias);
}

void check_graph_move() {
    Graph graph(3);
    graph.add_edge(0, 1, 1.0);
    graph.add_edge(1, 2, 2.0);
    graph.remove_edge(0, 1);
    Graph moved(std::move(graph));
    MIXDEX_CHECK(graph.n() == 0 && graph.get_edges().empty() && graph.is_connected());
    MIXDEX_CHECK(moved.n() == 3 && moved.edge_removed(0));
    graph = moved;
    MIXDEX_CHECK(graph.compute_components() == moved.compute_components());
    graph = std::move(moved);
    MIXDEX_CHECK(moved.n() == 0 && graph.get_edges().size() == 2);
    self_move(graph);
    MIXDEX_CHECK(graph.n() == 3 && graph.edge_removed(0));
}

void check_heap_move() {
    FixedMaxHeap heap(2);
    heap.try_insert(1.0, 0);
    FixedMaxHeap moved(std::move(heap));
    MIXDEX_CHECK(heap.size() == 0 && heap.farthest() == 0.0);
    MIXDEX_CHECK(moved.size() == 1 && moved.farthest() == 1.0);
    heap = moved;
    MIXDEX_CHECK(heap.sorted() == moved.sorted());
    heap = std::move(moved);
    self_move(heap);
    MIXDEX_CHECK(heap.farthest() == 1.0 && moved.size() == 0);
    moved.reset(1);
    moved.try_insert(2.0, 1);
    MIXDEX_CHECK(moved.farthest() == 2.0);
}

void check_tree_move(const Dataset& data) {
    auto tree = copied_tree(data);
    MIXDEX_CHECK(tree.call_metric(0, 1) == 1.0 && tree.core_dist()->at(2) == 0.4);
    auto moved = std::move(tree);
    MIXDEX_CHECK(moved.call_metric(0, 1) == 1.0 && moved.core_dist()->at(2) == 0.4);
    MIXDEX_CHECK(tree.root() == kInvalidIdx && tree.n_rows() == 0 && tree.nodes().empty());
    MIXDEX_CHECK(tree.core_dist() == nullptr && tree.knn(0, 1).empty());
}

void check_index_move(const Dataset& data) {
    Index index(data);
    Index shared(std::move(index));
    MIXDEX_CHECK(index.n_rows() == 3 && &index.search() == &shared.search());
    Index assigned(data, SearchMethod::BruteForce);
    assigned = std::move(shared);
    MIXDEX_CHECK(&assigned.search() == &index.search());
    MIXDEX_CHECK(&shared.search() == &index.search());
}

void check_lof_move(const Dataset& data) {
    LOF model(data, 1);
    const auto scores = model.scores();
    LOF fitted(std::move(model));
    MIXDEX_CHECK(model.k() == 0 && &model.dataset() == &data && model.scores().empty());
    MIXDEX_CHECK(fitted.k() == 1 && fitted.scores() == scores);
    check_throws<std::logic_error>([&] {
        model.score({}, {}, 0);
    });
    model = fitted;
    MIXDEX_CHECK(model.scores() == scores);
    model = std::move(fitted);
    self_move(model);
    MIXDEX_CHECK(model.scores() == scores && fitted.k() == 0 && fitted.scores().empty());
}

void check_search_summaries() {
    Dataset data({0., 1., 2., 3.},
                 {0, 0, 1, 0, 2, 1, 3, 1},
                 4,
                 1,
                 2,
                 {FeatureType::Numeric, FeatureType::Categorical, FeatureType::Categorical},
                 {NumericType::Continuous},
                 {"x", "tags", "kind"});
    data.set_category_sets(0, {{}, {1}, {2}, {1, 2}});
    check_throws<std::invalid_argument>([&] {
        BallTree invalid(data, 1, static_cast<BallTree::Summaries>(-1));
    });
    BallTree full(data, 1);
    BallTree compact(data, 1, BallTree::Summaries::SearchOnly);
    MIXDEX_CHECK(full.has_diagnostics() && !compact.has_diagnostics());
    MIXDEX_CHECK(full.indices() == compact.indices());
    MIXDEX_CHECK(full.nodes()[0].cat_present[0].size() == 4);
    MIXDEX_CHECK(full.nodes()[0].radius_num > 0.0);
    const std::array<unsigned char, 4> active{1, 1, 0, 1};
    for (int i = 0; i < data.n_rows(); ++i)
    {
        MIXDEX_CHECK(full.knn(i, 2) == compact.knn(i, 2));
        MIXDEX_CHECK(full.radius_query(i, 1.) == compact.radius_query(i, 1.));
        MIXDEX_CHECK(full.knn_filtered(data.row(i), 2, active) ==
                     compact.knn_filtered(data.row(i), 2, active));
    }
    const std::vector<double> core{0.25, 0.5, 0.75, 1.};
    full.set_core_dist(core);
    compact.set_core_dist(core);
    auto copy = compact;
    BallTree moved(std::move(copy));
    MIXDEX_CHECK(!moved.has_diagnostics() && full.mreach_nodes()[0].radius > 0.);
    for (int i = 0; i < static_cast<int>(full.nodes().size()); ++i)
    {
        const auto& node = moved.nodes()[i];
        MIXDEX_CHECK(node.center_idx == kInvalidIdx && node.radius_num == 0.);
        MIXDEX_CHECK(node.cat_present[0].size() == 0);
        MIXDEX_CHECK(node.cat_present[1].size() == full.nodes()[i].cat_present[1].size());
        MIXDEX_CHECK(moved.mreach_nodes()[i].radius == 0.);
        MIXDEX_CHECK(moved.mreach_nodes()[i].min_core == full.mreach_nodes()[i].min_core);
        for (int j = 0; j < static_cast<int>(full.nodes().size()); ++j)
        {
            MIXDEX_CHECK(moved.lower_bound_mreach_node(i, j) == full.lower_bound_mreach_node(i, j));
        }
    }
}

void check_dataset_borrowers() {
    mixdex::Dataset data({0., 1., 2.},
                         {},
                         3,
                         1,
                         0,
                         {mixdex::FeatureType::Numeric},
                         {mixdex::NumericType::Continuous},
                         {"x"});
    check_tree_move(data);
    check_index_move(data);
    check_lof_move(data);
}

}  // namespace

int main() {
    check_search_summaries();
    check_dataset_borrowers();
    check_graph_move();
    check_heap_move();
    return 0;
}
