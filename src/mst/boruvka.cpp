/// @file boruvka.cpp

#include "mixdex/mst/boruvka.hpp"

#include <algorithm>
#include <cmath>
#include <span>
#include <stdexcept>
#include <tuple>

#include "mixdex/utils/aliases.hpp"
#include "mixdex/utils/checked_arithmetic.hpp"
#include "mixdex/utils/constants.hpp"
#include "mixdex/utils/exceptions.hpp"
#include "mixdex/utils/parallel.hpp"
#include "mixdex/utils/uf.hpp"

namespace mixdex {

namespace {

// Order candidates by exact (weight, min(u,v), max(u,v)) for reproducible ties.
// Tolerant equality is not transitive and can prevent replacing an infinite sentinel.
bool better_candidate(const Edge& incumbent, const Edge& candidate) {
    if (candidate.w != incumbent.w)
    {
        return candidate.w < incumbent.w;
    }
    int lo = std::min(candidate.u, candidate.v), hi = std::max(candidate.u, candidate.v);
    int inc_lo = std::min(incumbent.u, incumbent.v), inc_hi = std::max(incumbent.u, incumbent.v);
    return std::tie(lo, hi) < std::tie(inc_lo, inc_hi);
}

void collect_chunk_candidates(std::span<const Edge> chunk, const UF& uf, std::vector<Edge>& best) {
    for (const Edge& edge : chunk)
    {
        const int from = uf.find_root(edge.u);
        const int to = uf.find_root(edge.v);
        if (from == to)
        {
            continue;
        }
        if (better_candidate(best[from], edge))
        {
            best[from] = edge;
        }
        if (better_candidate(best[to], edge))
        {
            best[to] = edge;
        }
    }
}

void merge_candidate_tables(const std::vector<std::vector<Edge>>& local, std::vector<Edge>& best) {
    for (const auto& table : local)
    {
        for (std::size_t component = 0; component < table.size(); ++component)
        {
            const Edge& edge = table[component];
            if (edge.u == kInvalidIdx)
            {
                continue;
            }
            if (better_candidate(best[component], edge))
            {
                best[component] = edge;
            }
        }
    }
}

bool connect_candidates(const std::vector<Edge>& best,
                        UF& uf,
                        std::vector<Edge>& mst,
                        std::size_t target_size) {
    bool any = false;
    for (const Edge& edge : best)
    {
        if (edge.u == kInvalidIdx)
        {
            continue;
        }
        if (uf.unite(edge.u, edge.v) == kInvalidIdx)
        {
            continue;
        }
        mst.push_back(edge);
        any = true;
        if (mst.size() == target_size)
        {
            break;
        }
    }
    return any;
}

}  // namespace

std::vector<Edge> boruvka(const std::vector<Edge>& edges, int n) {
    if (n < 0)
    {
        mixdex::detail::fail<std::invalid_argument>("vertex count must be nonnegative");
    }
    const Idx m = detail::checked_index_size(edges.size());
    for (const auto& e : edges)
    {
        detail::check_edge_vertices(e, n);
        if (std::isnan(e.w))
        {
            mixdex::detail::fail<std::invalid_argument>("edge weight must not be NaN");
        }
    }
    if (n == 0)
    {
        return {};
    }

    UF uf(n);
    std::vector<Edge> mst;
    mst.reserve(n - 1);

    const int thread_count = std::max(1, MIXDEX_OMP_MAX_THREADS());
    const Edge none{kInvalidIdx, kInvalidIdx, constants::kInf};
    std::vector<std::vector<Edge>> local_best(thread_count, std::vector<Edge>(n, none));
    const auto target_size = static_cast<std::size_t>(n - 1);

    while (mst.size() < target_size)
    {
        std::vector<Edge> best(n, none);
        for (auto& table : local_best)
        {
            std::fill(table.begin(), table.end(), none);
        }

        parallel_for<Schedule::Static>(thread_count, [&](int t) {
            const int begin = chunk_begin(m, thread_count, t);
            const int end = chunk_begin(m, thread_count, t + 1);
            collect_chunk_candidates(
                std::span(edges).subspan(static_cast<std::size_t>(begin),
                                         static_cast<std::size_t>(end - begin)),
                uf,
                local_best[t]);
        });

        merge_candidate_tables(local_best, best);
        const bool any = connect_candidates(best, uf, mst, target_size);

        uf.flatten();

        if (!any)
        {
            break;
        }
    }

    return mst;
}

std::vector<Edge> boruvka(const Graph& g) {
    const auto& edges = g.get_edges();
    const auto count = detail::checked_index_size(edges.size());
    int first_removed = 0;
    while (first_removed < count && !g.edge_removed(first_removed))
    {
        ++first_removed;
    }
    if (first_removed == count)
    {
        return boruvka(edges, g.n());
    }

    std::vector<Edge> active;
    active.reserve(edges.size() - 1);
    active.insert(active.end(), edges.begin(), edges.begin() + first_removed);
    for (Idx i = first_removed + 1; i < count; ++i)
    {
        if (!g.edge_removed(i))
        {
            active.push_back(edges[i]);
        }
    }
    return boruvka(active, g.n());
}

}  // namespace mixdex
