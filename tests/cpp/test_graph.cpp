/// @file test_graph.cpp

#include <limits>
#include <stdexcept>
#include <vector>

#include "allocation_failure.hpp"
#include "mixdex/mst/boruvka.hpp"
#include "mixdex/utils/graph.hpp"
#include "test_check.hpp"

using mixdex::Graph;

namespace {
using mixdex::test::check_throws;

void check_graph_contracts() {
    check_throws<std::invalid_argument>([] {
        Graph g(-1);
    });
    check_throws<std::invalid_argument>([] {
        Graph g(2, -1);
    });
    check_throws<std::length_error>([] {
        Graph g(std::numeric_limits<int>::max(), std::numeric_limits<int>::max());
    });

    Graph empty;
    MIXDEX_CHECK(empty.is_connected());
    check_throws<std::invalid_argument>([&] {
        empty.add_edge(0, 0, 1);
    });
    Graph graph(3);
    check_throws<std::invalid_argument>([&] {
        graph.add_edge(-1, 0, 1);
    });
    check_throws<std::invalid_argument>([&] {
        graph.add_edge(0, 3, 1);
    });
    MIXDEX_CHECK(graph.get_edges().empty());
    graph.add_edge(0, 1, 2);
    graph.add_edge(1, 2, 3);
    MIXDEX_CHECK(graph.is_connected());
    MIXDEX_CHECK(graph.incident_edges(1).size() == 2);
    graph.remove_edge(1, 2);
    graph.remove_edge(1, 2);
    MIXDEX_CHECK(!graph.is_connected());
    const auto forest = mixdex::boruvka(graph);
    MIXDEX_CHECK(forest.size() == 1 && forest.front().u == 0 && forest.front().v == 1);
    graph.add_edge(1, 2, 5);
    graph.add_edge(1, 2, 7);
    graph.remove_edge(1, 2);
    const auto after_removal = mixdex::boruvka(graph);
    MIXDEX_CHECK(after_removal.size() == 2);
    MIXDEX_CHECK(after_removal[0].w == 2 && after_removal[1].w == 7);
    check_throws<std::invalid_argument>([&] {
        graph.remove_edge(-1, 1);
    });
    check_throws<std::invalid_argument>([&] {
        graph.incident_edges(3);
    });
    check_throws<std::invalid_argument>([&] {
        graph.compute_components_subset({0, 3});
    });
}

void check_components() {
    Graph graph(5);
    graph.add_edge(0, 1, 1.0);
    graph.add_edge(1, 2, 1.0);
    graph.add_edge(2, 3, 1.0);
    MIXDEX_CHECK(graph.compute_components_subset({0, 2, 3}) == std::vector<int>{0, 1, 1});

    graph.remove_edge(1, 2);
    MIXDEX_CHECK(graph.compute_components() == std::vector<int>{0, 0, 1, 1, 2});
    MIXDEX_CHECK(graph.compute_components_subset({3, 0, 2, 1, 4, 3}) ==
                 std::vector<int>{0, 1, 0, 1, 2, 0});
}

#ifndef MIXDEX_TEST_TSAN
void check_allocation_failures() {
    for (int target : {0, 1})
    {
        const int allocations = target == 0 ? 3 : 4;
        for (int failure = 0; failure < allocations; ++failure)
        {
            Graph graph(2);
            mixdex::test::check_allocation_failure(failure, [&] {
                graph.add_edge(0, target, 1);
            });
            MIXDEX_CHECK(graph.get_edges().empty());
            MIXDEX_CHECK(graph.incident_edges(0).empty() && graph.incident_edges(1).empty());
            graph.add_edge(0, target, 1);
            MIXDEX_CHECK(graph.get_edges().size() == 1 && !graph.edge_removed(0));
            MIXDEX_CHECK(graph.incident_edges(0).size() == (target == 0 ? 2u : 1u));
            MIXDEX_CHECK(graph.is_connected() == (target == 1));
        }
    }
}
#endif

}  // namespace

int main() {
    check_graph_contracts();
    check_components();
#ifndef MIXDEX_TEST_TSAN
    check_allocation_failures();
#endif
    return 0;
}
