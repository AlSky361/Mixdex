/// @file lof.cpp

// Method references: docs/references.md#outliers-and-classification
#include "mixdex/algorithms/outlier/lof.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "mixdex/utils/aliases.hpp"
#include "mixdex/utils/checked_arithmetic.hpp"
#include "mixdex/utils/constants.hpp"
#include "mixdex/utils/exceptions.hpp"
#include "mixdex/utils/parallel.hpp"

namespace mixdex {

namespace {

void check_neighbor_count(std::size_t count, std::size_t k) {
    if (count != k)
    {
        mixdex::detail::fail<std::invalid_argument>("LOF: search must return exactly k neighbors");
    }
}

constexpr char kInvalidNeighbor[] = "LOF: neighbor row out of range";

void check_lof_k(int k, int n) {
    if (k < 1 || k >= n)
    {
        mixdex::detail::fail<std::invalid_argument>("LOF: k must be in [1, n-1]");
    }
}

const Dataset& training_dataset(const std::shared_ptr<const NeighbourSearch>& search) {
    if (!search)
    {
        mixdex::detail::fail<std::invalid_argument>("LOF: search must not be null");
    }
    return search->dataset();
}

}  // namespace

LOF::LOF(const Dataset& data, int k, SearchMethod method, int leaf_size) : revision_(data), k_(k) {
    check_lof_k(k, static_cast<int>(data.n_rows()));

    search_ = make_search(data, method, leaf_size);
    fit();
}

LOF::LOF(std::shared_ptr<const NeighbourSearch> search, int k) :
    revision_(training_dataset(search)), search_(std::move(search)), k_(k) {
    check_lof_k(k, search_->n_rows());
    fit();
}

LOF::LOF(LOF&& other) noexcept : revision_(other.revision_) {
    swap_storage(other);
}

LOF& LOF::operator=(const LOF& other) {
    LOF copy(other);
    swap_storage(copy);
    return *this;
}

LOF& LOF::operator=(LOF&& other) noexcept {
    LOF moved(std::move(other));
    swap_storage(moved);
    return *this;
}

void LOF::swap_storage(LOF& other) noexcept {
    std::swap(revision_, other.revision_);
    search_.swap(other.search_);
    std::swap(k_, other.k_);
    kdist_.swap(other.kdist_);
    lrd_.swap(other.lrd_);
    lof_.swap(other.lof_);
}

void LOF::fit() {
    const int n = search_->n_rows();
    const int k = k_;

    const std::size_t neighbor_count = static_cast<std::size_t>(k);
    const auto count = detail::checked_size_product(static_cast<std::size_t>(n), neighbor_count);
    std::vector<int> nb_idx(count);
    std::vector<double> nb_dist(count);

    parallel_for(n, [&](Idx i) {
        const auto nb = search_->knn(i, k);
        check_neighbor_count(nb.size(), neighbor_count);
        for (std::size_t t = 0; t < neighbor_count; ++t)
        {
            nb_idx[i * neighbor_count + t] =
                detail::checked_row_index(nb[t].first, n, kInvalidNeighbor);
            nb_dist[i * neighbor_count + t] = nb[t].second;
        }
    });

    kdist_.resize(n);
    for (Idx i = 0; i < n; ++i)
    {
        kdist_[i] = nb_dist[i * neighbor_count + neighbor_count - 1];
    }

    lrd_.resize(n);
    parallel_for(n, [&](Idx i) {
        double sum = 0.0;
        for (std::size_t t = 0; t < neighbor_count; ++t)
        {
            sum +=
                std::max(kdist_[nb_idx[i * neighbor_count + t]], nb_dist[i * neighbor_count + t]);
        }
        lrd_[i] = 1.0 / (sum / k + constants::kLofLrdRegularizer);
    });

    lof_.resize(n);
    parallel_for(n, [&](Idx i) {
        double sum = 0.0;
        for (std::size_t t = 0; t < neighbor_count; ++t)
        {
            sum += lrd_[nb_idx[i * neighbor_count + t]];
        }
        lof_[i] = (sum / k) / lrd_[i];
    });
}

void LOF::check_fresh() const {
    if (!search_)
    {
        mixdex::detail::fail<std::logic_error>("LOF: model is unfitted");
    }
    revision_.require_current("LOF: Dataset has changed; refit the model");
}

std::vector<double> LOF::score(std::span<const double> num,
                               std::span<const int> cat,
                               std::size_t m) const {
    check_fresh();
    return detail::map_query_batch<double>(*search_, num, cat, m, [&](const RowView& row) {
        const auto nb = search_->knn(row, k_);
        check_neighbor_count(nb.size(), static_cast<std::size_t>(k_));
        double reach = 0.0, lrd_sum = 0.0;
        for (const auto& [neighbor, d] : nb)
        {
            const Idx j = detail::checked_row_index(neighbor, kdist_.size(), kInvalidNeighbor);
            reach += std::max(kdist_[j], d);
            lrd_sum += lrd_[j];
        }
        const double lrd_q = 1.0 / (reach / k_ + constants::kLofLrdRegularizer);
        return (lrd_sum / k_) / lrd_q;
    });
}

}  // namespace mixdex
