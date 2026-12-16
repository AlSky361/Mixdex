/// @file brute_force.hpp
/// @brief Declares exhaustive neighbor search.

#pragma once
#include <vector>

#include "mixdex/data/dataset.hpp"
#include "mixdex/density/mreach/mreach.hpp"
#include "mixdex/distance.hpp"
#include "mixdex/index/neighbours.hpp"
#include "mixdex/utils/aliases.hpp"
#include "mixdex/utils/fm_heap.hpp"

namespace mixdex {

/// @brief Searches the entire borrowed dataset using the active distance.
template <typename Metric>
class BruteForceSearch : public MutualReachabilitySearch {
public:
    /// @brief Borrows a Dataset that outlives the search.
    /// @param dataset Data used by the search and the metric.
    /// @param metric_fn Callable for distances between indexed row positions.
    BruteForceSearch(const Dataset& dataset, Metric metric_fn) : data(dataset), metric_(metric_fn) {
    }

    BruteForceSearch(const Dataset&&, Metric) = delete;

    std::vector<std::pair<int, double>> knn(Idx query_idx, int k) const override;

    std::vector<std::pair<int, double>> radius_query(Idx query_idx, double r) const override;

    std::vector<std::pair<int, double>> knn(const RowView& q, int k) const override;

    std::vector<std::pair<int, double>> radius_query(const RowView& q, double r) const override;

    const Dataset& dataset() const noexcept override {
        return data;
    }

    void check_external_ready() const override {
        require_composite_query(!core_.empty());
    }

    int n_rows() const noexcept override {
        return data.n_rows();
    }

    void set_core_dist(const std::vector<double>& cd) override {
        check_core_distances(cd);
        core_ = cd;
    }

    const Dataset& data;  ///< Borrowed storage shared with the distance callable.

private:
    Metric metric_;
    std::vector<double> core_;

    template <class Visit>
    void visit_rows(int excluded, Visit visit) const;

    double dist(Idx i, Idx j) const {
        if (core_.empty())
        {
            return metric_(i, j);
        }
        return mreach_distance(core_, i, j, metric_);
    }
};

}  // namespace mixdex

#include "mixdex/index/brute_force/brute_force.ipp"
