/// @file test_dt_boruvka.cpp

// Compare dual-tree MST weights with Prim and validate statistics.
// TSan also checks counters and component best-weight updates.
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "../../src/mst/dt_boruvka_internal.hpp"
#include "mixdex/density/core/core.hpp"
#include "mixdex/index/ball_tree/ball_tree.hpp"
#include "mixdex/mst/dt_boruvka.hpp"
#include "mixdex/synthetic/synthetic.hpp"
#include "test_check.hpp"

namespace {

using namespace mixdex;
using mixdex::test::check_throws;

// O(n^2) Prim reference using the same mutual-reachability distance.
double prim_weight(const BallTree& tree, int n) {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    std::vector<double> best(n, kInf);
    std::vector<char> in(n, 0);
    best[0] = 0.0;
    double total = 0.0;
    for (int it = 0; it < n; ++it)
    {
        int u = -1;
        for (int v = 0; v < n; ++v)
        {
            if (!in[v] && (u < 0 || best[v] < best[u]))
            {
                u = v;
            }
        }
        in[u] = 1;
        total += best[u];
        for (int v = 0; v < n; ++v)
        {
            if (in[v])
            {
                continue;
            }
            const double weight = tree.call_metric(u, v);
            if (weight < best[v])
            {
                best[v] = weight;
            }
        }
    }
    return total;
}

void run_case(std::size_t n, double p_cat, int m_pts, int leaf_size, std::uint64_t seed) {
    SyntheticParams p;
    p.n = n;
    p.d_num = 3;
    p.n_clusters = 4;
    p.p_cat = p_cat;
    p.seed = seed;
    const SyntheticResult syn = make_synthetic(p);

    BallTree tree(syn.dataset, leaf_size);
    tree.set_core_dist(core_distances(tree, m_pts));
    const int nn = tree.n_rows();

    const double ref = prim_weight(tree, nn);

    const DTBoruvkaResult res = dual_tree_boruvka_with_stats(tree);
    MIXDEX_CHECK(static_cast<int>(res.edges.size()) == nn - 1);
    double got = 0.0;
    for (const Edge& e : res.edges)
    {
        got += e.w;
    }
    MIXDEX_CHECK(mixdex::test::close(got, ref, 1e-9 * (1.0 + std::fabs(ref))));

    const std::vector<Edge> plain = dual_tree_boruvka(tree);
    double got2 = 0.0;
    for (const Edge& e : plain)
    {
        got2 += e.w;
    }
    MIXDEX_CHECK(mixdex::test::close(got2, ref, 1e-9 * (1.0 + std::fabs(ref))));

    const DTBoruvkaStats& s = res.stats;
    MIXDEX_CHECK(s.total_calls > 0);
    MIXDEX_CHECK(s.pruned_calls >= 0 && s.pruned_calls <= s.total_calls);
    MIXDEX_CHECK(s.zero_lb_calls >= 0 && s.zero_lb_calls <= s.total_calls);
    MIXDEX_CHECK(s.leaf_pairs >= 0 && s.leaf_pairs <= s.total_calls);
    MIXDEX_CHECK(s.metric_calls >= 0 && s.fast_skipped >= 0);
    MIXDEX_CHECK(s.iterations >= 1);
}

void check_node_pair_bound(const BallTree& tree, int a, int b) {
    const auto& left = tree.nodes()[a];
    const auto& right = tree.nodes()[b];
    const auto& indices = tree.indices();
    const double bound = tree.lower_bound_mreach_node(a, b);
    for (int i = left.low; i < left.high; ++i)
    {
        for (int j = right.low; j < right.high; ++j)
        {
            MIXDEX_CHECK(bound <= tree.call_metric(indices[i], indices[j]));
        }
    }
}

void check_subnormal_mst() {
    constexpr double kStep = std::numeric_limits<double>::denorm_min();
    constexpr double kExpectedWeight = 66 * kStep;
    Dataset data({-40 * kStep, -27 * kStep, -34 * kStep, -17 * kStep, -12 * kStep, -22 * kStep},
                 {0, 1, 0, 1, 0, 1},
                 6,
                 1,
                 1,
                 {FeatureType::Numeric, FeatureType::Categorical},
                 {NumericType::Continuous},
                 {"x", "category"});
    data.set_weights({0.3, 8 * kStep});
    BallTree tree(data, 1);
    tree.set_core_dist({4 * kStep, kStep, 3 * kStep, 2 * kStep, 0, 2 * kStep});

    // These sums are exact integer multiples of the minimum subnormal.
    MIXDEX_CHECK(prim_weight(tree, data.n_rows()) == kExpectedWeight);
    for (bool deterministic : {true, false})
    {
        const auto edges = dual_tree_boruvka(tree, deterministic);
        MIXDEX_CHECK(edges.size() == 5);
        double total = 0.0;
        for (const Edge& edge : edges)
        {
            total += edge.w;
        }
        MIXDEX_CHECK(total == kExpectedWeight);
    }

    const int nodes = static_cast<int>(tree.nodes().size());
    for (int a = 0; a < nodes; ++a)
    {
        for (int b = a; b < nodes; ++b)
        {
            check_node_pair_bound(tree, a, b);
        }
    }
}

void check_counter_exhaustion() {
    detail::CounterPool pool(1);
    auto& local = pool.local();
    constexpr Count kMax = std::numeric_limits<Count>::max();
    local.metric_calls = kMax - 1;
    local.increment(local.metric_calls);
    MIXDEX_CHECK(detail::total_counters(pool).metric_calls == kMax);

    local.increment(local.metric_calls);
    MIXDEX_CHECK(local.metric_calls == kMax);
    check_throws<std::overflow_error>([&] {
        detail::total_counters(pool);
    });
}

void check_against_prim() {
    run_case(600, 0.0, 5, 8, 1);
    run_case(600, 0.4, 5, 8, 2);
    run_case(900, 0.0, 1, 4, 3);
    run_case(900, 0.7, 8, 16, 4);
}

}  // namespace

int main() {
    check_counter_exhaustion();
    check_subnormal_mst();
    check_against_prim();
    return 0;
}
