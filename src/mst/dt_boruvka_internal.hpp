/// @file dt_boruvka_internal.hpp
/// @brief Shares dual-tree Boruvka state and traversal helpers.

#pragma once
#include <algorithm>
#include <atomic>
#include <limits>
#include <mutex>
#include <tuple>
#include <vector>

#include "mixdex/mst/dt_boruvka.hpp"
#include "mixdex/utils/aliases.hpp"
#include "mixdex/utils/constants.hpp"
#include "mixdex/utils/omp_macros.hpp"
#include "mixdex/utils/per_thread.hpp"
#include "mixdex/utils/uf.hpp"

namespace mixdex::detail {
using constants::kInf;

/// @brief Accumulates traversal counters in one worker slot.
struct ThreadCounters {
    Count total_calls{0};    ///< @copydoc mixdex::DTBoruvkaStats::total_calls
    Count pruned_calls{0};   ///< @copydoc mixdex::DTBoruvkaStats::pruned_calls
    Count zero_lb_calls{0};  ///< @copydoc mixdex::DTBoruvkaStats::zero_lb_calls
    Count leaf_pairs{0};     ///< @copydoc mixdex::DTBoruvkaStats::leaf_pairs
    Count metric_calls{0};   ///< @copydoc mixdex::DTBoruvkaStats::metric_calls
    Count fast_skipped{0};   ///< @copydoc mixdex::DTBoruvkaStats::fast_skipped
    bool overflow{false};    ///< Set by an increment that would wrap.

    /// @param[in,out] value Local counter. On exhaustion, records failure for the post-task
    /// reduction.
    void increment(Count& value) noexcept {
        if (value == std::numeric_limits<Count>::max())
        {
            overflow = true;
        }
        else
        {
            ++value;
        }
    }
};

/// One slot per worker, combined after traversal tasks join.
using CounterPool = PerThread<ThreadCounters>;

/// @brief Shares component and candidate state across a Boruvka run.
struct DTBState {
    const BallTree& tree;      ///< Borrowed search tree for the run.
    const bool deterministic;  ///< Keeps finite ties for endpoint-based ordering.
    UF uf;                     ///< Components fixed while traversal tasks run.

    std::vector<Edge> best_edge;  ///< Candidates protected by the locks below.

    std::vector<std::atomic<double>>
        comp_best_w;                          ///< Atomic cutoffs read without the candidate mutex.
    std::vector<std::mutex> component_locks;  ///< One lock per candidate slot.

    CounterPool counters;  ///< Worker-local counters across rounds.

    /// @param t Search tree that outlives the traversal state.
    /// @param det Whether to keep finite weight ties for deterministic endpoint ordering.
    DTBState(const BallTree& t, bool det);

    /// @param c Current component representative.
    /// @return A snapshot of its best weight, or positive infinity until a candidate is accepted.
    double best_w(int c) const noexcept {
        return comp_best_w[static_cast<std::size_t>(c)].load(std::memory_order_relaxed);
    }

    /// @brief Resets component cutoffs to positive infinity between rounds.
    void reset_best_w() noexcept;

    /// @return Number of vertices represented by the tree.
    int n() const noexcept {
        return tree.n_rows();
    }

    /// @param candidate_w Candidate weight or lower bound.
    /// @param incumbent_w Current weight cutoff.
    /// @return Whether the candidate may improve the result under the active tie policy.
    bool may_improve(double candidate_w, double incumbent_w) const noexcept {
        if (candidate_w < incumbent_w)
        {
            return true;
        }
        return deterministic && candidate_w == incumbent_w && candidate_w < kInf;
    }

    /// @param incumbent Best candidate seen so far.
    /// @param i,j Endpoints of the new candidate.
    /// @param w Candidate weight.
    /// @return Whether the weight and ordered endpoint key is smaller.
    static bool better_candidate(const Edge& incumbent, Idx i, Idx j, double w) {
        if (w != incumbent.w)
        {
            return w < incumbent.w;
        }
        int lo = std::min(i, j), hi = std::max(i, j);
        int inc_lo = std::min(incumbent.u, incumbent.v);
        int inc_hi = std::max(incumbent.u, incumbent.v);
        return std::tie(lo, hi) < std::tie(inc_lo, inc_hi);
    }

    /// @brief Updates one component candidate under its lock.
    /// @param c Component representative.
    /// @param i,j Candidate edge endpoints.
    /// @param w Candidate edge weight.
    void update_component(int c, Idx i, Idx j, double w) {
        if (!may_improve(w, best_w(c)))
        {
            return;
        }
        std::lock_guard lock(component_locks[static_cast<std::size_t>(c)]);
        if (better_candidate(best_edge[c], i, j, w))
        {
            best_edge[c] = {i, j, w};
            comp_best_w[static_cast<std::size_t>(c)].store(w, std::memory_order_relaxed);
        }
    }

    /// @param low,high First node's half-open range in tree order.
    /// @param rlow,rhigh Second node's half-open range in tree order.
    /// @param lb Node-pair distance lower bound.
    /// @return Whether every touched component already has a sufficient candidate.
    bool can_prune(int low, int high, int rlow, int rhigh, double lb) {
        const auto& idx = tree.indices();
        for (Idx i = low; i < high; ++i)
        {
            int ci = uf.find_root(idx[i]);
            if (may_improve(lb, best_w(ci)))
            {
                return false;
            }
        }
        for (Idx i = rlow; i < rhigh; ++i)
        {
            int ci = uf.find_root(idx[i]);
            if (may_improve(lb, best_w(ci)))
            {
                return false;
            }
        }
        return true;
    }

    /// @brief Merges accepted edges after the tasks join and resets the round.
    /// @param[in,out] mst_edges Forest edges to append to.
    /// @return Number of component merges.
    int merge_and_collect(std::vector<Edge>& mst_edges);
};

/// @param pool Worker counters after tasks have joined.
/// @return The combined counters.
/// @throws std::overflow_error If a slot or the reduction overflowed.
ThreadCounters total_counters(const CounterPool& pool);

/// @brief Traverses node pairs to find outgoing candidates for this round.
/// @param[in,out] state Current components and candidate buffers.
void boruvka_iteration(DTBState& state);

}  // namespace mixdex::detail
