/// @file test_cond_tree_mcs1.cpp

// Regression: min_cluster_size=1 can create more than n clusters.
// Check invariants; ASan detects reference invalidation from insufficient reserve.
#ifdef MIXDEX_PROFILE_FASTPATH
#include <barrier>
#include <thread>
#endif

#include <algorithm>
#include <random>
#include <stdexcept>
#include <vector>

#ifdef MIXDEX_PROFILE_FASTPATH
#include "../../src/algorithms/hdbscan/cond_tree_internal.hpp"
#endif
#include "mixdex/algorithms/hdbscan/cond_tree.hpp"
#include "mixdex/algorithms/hdbscan/glosh.hpp"
#include "mixdex/utils/graph.hpp"
#include "test_check.hpp"

using namespace mixdex;
using mixdex::test::check_throws;

namespace {

bool order(const Edge& a, const Edge& b) {
    if (a.w != b.w)
    {
        return a.w > b.w;
    }
    bool as = a.u == a.v, bs = b.u == b.v;
    if (as != bs)
    {
        return bs;
    }
    if (a.u != b.u)
    {
        return a.u < b.u;
    }
    return a.v < b.v;
}

void check_singleton_self_edges() {
    constexpr int kPoints = 2;
    const std::vector<Edge> edges{{0, 1, 2.0}, {0, 0, 1.0}, {1, 1, 1.0}};
    std::vector<CondRow> rows;
    std::vector<double> birth;
    std::vector<int> final_cluster;
    int next_cl = 0;
    build_condensed_tree(edges, kPoints, 1, {1.0, 1.0}, rows, birth, next_cl, final_cluster);
    MIXDEX_CHECK(rows.size() == 4 && next_cl == 5);
    for (const CondRow& row : rows)
    {
        MIXDEX_CHECK(row.child_cl_size == 1);
        MIXDEX_CHECK(row.lambda == (row.child_cl < kPoints ? 1.0 : 0.5));
    }
    std::vector<int> labels;
    std::vector<double> stabilities;
    extract_clusters(rows, birth, kPoints, next_cl, final_cluster, labels, stabilities);
    const std::vector<int> expected_labels{0, 1};
    const std::vector<double> expected_stabilities{0.5, 0.5};
    MIXDEX_CHECK(labels == expected_labels);
    MIXDEX_CHECK(stabilities == expected_stabilities);
}

void check_redundant_edge_cut() {
    const std::vector<Edge> cycle{{0, 1, 3.0}, {1, 2, 2.0}, {2, 0, 1.0}};
    std::vector<CondRow> rows;
    std::vector<double> birth;
    std::vector<int> final_cluster;
    int next_cl = 0;
    build_condensed_tree(cycle, 3, 2, {0.0, 0.0, 0.0}, rows, birth, next_cl, final_cluster);
    MIXDEX_CHECK(rows.size() == 3 && next_cl == 4);
    for (const CondRow& row : rows)
    {
        MIXDEX_CHECK(row.parent_cl == 3);
        MIXDEX_CHECK(row.lambda == (row.child_cl == 1 ? 0.5 : 1.0));
    }
}

void check_unassigned_cluster() {
    // At lambda 1/4 the two pairs split. The first pair is left unassigned.
    constexpr int kPoints = 4;
    const std::vector<CondRow> rows{
        {4, 5, 0.25, 2},
        {4, 6, 0.25, 2},
        {5, 0, 1.0, 1},
        {5, 1, 1.0, 1},
        {6, 2, 0.5, 1},
        {6, 3, 0.5, 1},
    };
    std::vector<int> labels;
    std::vector<double> stabilities;
    extract_clusters(rows, {0.0, 0.25, 0.25}, kPoints, 7, {-1, -1, 6, 6}, labels, stabilities);
    const std::vector<int> expected{-1, -1, 0, 0};
    MIXDEX_CHECK(labels == expected);
    MIXDEX_CHECK(stabilities.size() == 1 && stabilities.front() == 0.5);
}

void check_isolated_vertices() {
    constexpr int kPoints = 3;
    std::vector<CondRow> rows;
    std::vector<double> birth;
    std::vector<int> final_cluster;
    int next_cl = 0;
    build_condensed_tree(
        {}, kPoints, 2, std::vector<double>(kPoints), rows, birth, next_cl, final_cluster);
    MIXDEX_CHECK(rows.size() == kPoints);
    MIXDEX_CHECK(birth == std::vector<double>{0.0});
    MIXDEX_CHECK(next_cl == kPoints + 1);
    MIXDEX_CHECK(final_cluster == std::vector<int>(kPoints, kPoints));
    std::vector<bool> emitted(kPoints);
    for (const CondRow& row : rows)
    {
        MIXDEX_CHECK(row.parent_cl == kPoints && row.child_cl >= 0 && row.child_cl < kPoints);
        MIXDEX_CHECK(row.lambda == 0.0 && row.child_cl_size == 1);
        MIXDEX_CHECK(!emitted[row.child_cl]);
        emitted[row.child_cl] = true;
    }
}

void check_inconsistent_rows() {
    constexpr int kPoints = 2;
    constexpr int kNextCluster = 4;
    for (const CondRow row :
         {CondRow{1, 0, 1.0, 1},
          CondRow{4, 0, 1.0, 1},
          CondRow{2, -1, 1.0, 1},
          CondRow{2, 4, 1.0, 1},
          CondRow{3, 2, 1.0, 1},
          CondRow{2, 2, 1.0, 1}})
    {
        std::vector<int> labels{9};
        std::vector<double> stabilities{3.0};
        check_throws<std::invalid_argument>([&] {
            extract_clusters({row}, {0.0, 1.0}, kPoints, kNextCluster, {2, 2}, labels, stabilities);
        });
        MIXDEX_CHECK(labels == std::vector<int>{9});
        MIXDEX_CHECK(stabilities == std::vector<double>{3.0});

        check_throws<std::invalid_argument>([&] {
            compute_glosh({}, {row}, {-1, 0}, kPoints, kNextCluster);
        });
    }
}

}  // namespace

#ifdef MIXDEX_PROFILE_FASTPATH
namespace {

void check_profile_concurrency() {
    constexpr int kRows = 64;
    constexpr int kRepeats = 4;
    std::vector<Edge> edges;
    for (int i = 0; i + 1 < kRows; ++i)
    {
        edges.emplace_back(i, i + 1, static_cast<double>(kRows - i));
    }
    const std::vector<double> core(kRows, 1.0);
    detail::fast_path_profile(true);
    std::barrier start(2);
    auto run = [&] {
        std::vector<CondRow> rows;
        std::vector<double> birth;
        std::vector<int> final_cluster;
        int next = 0;
        start.arrive_and_wait();
        for (int i = 0; i < kRepeats; ++i)
        {
            build_condensed_tree(edges, kRows, 2, core, rows, birth, next, final_cluster);
        }
    };
    {
        std::jthread first(run), second(run);
    }

    const auto stats = detail::fast_path_profile(true);
    MIXDEX_CHECK(stats.hot_steps == 2 * kRepeats * (kRows - 50));
    MIXDEX_CHECK(stats.ok == stats.hot_steps);
    MIXDEX_CHECK(detail::fast_path_profile(false).hot_steps == 0);
}

}  // namespace
#endif

namespace {

void check_random_condensed_trees() {
    std::mt19937 rng(2024);
    int max_clusters_seen_over_n = 0;
    for (int sc = 0; sc < 600; ++sc)
    {
        const int n = 2 + static_cast<int>(rng() % 40);
        const int mcs = 1 + static_cast<int>(rng() % 3);  // 1, 2, 3
        std::vector<int> perm(n);
        for (int i = 0; i < n; ++i)
        {
            perm[i] = i;
        }
        for (int i = n - 1; i > 0; --i)
        {
            std::swap(perm[i], perm[rng() % (i + 1)]);
        }

        std::vector<Edge> edges;
        for (int i = 1; i < n; ++i)
        {
            int p = perm[rng() % i];
            edges.emplace_back(
                p, perm[i], 1.0 + static_cast<double>(rng() % 4));  // Exercise frequent ties.
        }
        std::vector<double> core(n, 0.0);
        for (int i = 0; i < n; ++i)
        {
            if (rng() % 3)
            {
                core[i] = 0.5 + static_cast<double>(rng() % 3);
                edges.emplace_back(i, i, core[i]);
            }
        }
        std::stable_sort(edges.begin(), edges.end(), order);

        std::vector<CondRow> rows;
        std::vector<double> lambda_birth;
        std::vector<int> final_cluster;
        int next_cl = 0;
        build_condensed_tree(edges, n, mcs, core, rows, lambda_birth, next_cl, final_cluster);

        const int n_cl = next_cl - n;  // Include the root.
        MIXDEX_CHECK(n_cl >= 1);
        MIXDEX_CHECK(n_cl <= 2 * n);
        MIXDEX_CHECK(static_cast<int>(lambda_birth.size()) == n_cl);
        max_clusters_seen_over_n = std::max(max_clusters_seen_over_n, n_cl - n);

        std::vector<int> point_rows(n, 0);
        for (const auto& r : rows)
        {
            MIXDEX_CHECK(r.parent_cl >= n && r.parent_cl < next_cl);
            MIXDEX_CHECK(r.child_cl_size >= 1);
            if (r.child_cl < n)
            {
                MIXDEX_CHECK(r.child_cl >= 0);
                MIXDEX_CHECK(r.child_cl_size == 1);
                ++point_rows[r.child_cl];
            }
            else
            {
                MIXDEX_CHECK(r.child_cl > n && r.child_cl < next_cl);
            }
        }
        // Each point may leave the condensed tree at most once.
        for (int p = 0; p < n; ++p)
        {
            MIXDEX_CHECK(point_rows[p] <= 1);
        }

        std::vector<int> labels;
        std::vector<double> stab;
        extract_clusters(rows, lambda_birth, n, next_cl, final_cluster, labels, stab);
        MIXDEX_CHECK(static_cast<int>(labels.size()) == n);
    }
    // Require coverage of the more-than-n-clusters case.
    MIXDEX_CHECK(max_clusters_seen_over_n >= 1);
}

}  // namespace

int main() {
#ifdef MIXDEX_PROFILE_FASTPATH
    check_profile_concurrency();
#endif
    check_isolated_vertices();
    check_inconsistent_rows();
    check_unassigned_cluster();
    check_redundant_edge_cut();
    check_singleton_self_edges();
    check_random_condensed_trees();
    return 0;
}
