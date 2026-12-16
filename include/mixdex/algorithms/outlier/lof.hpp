/// @file lof.hpp
/// @brief Declares Local Outlier Factor scoring.

#pragma once
#include <cstddef>
#include <memory>
#include <span>
#include <vector>

#include "mixdex/data/dataset.hpp"
#include "mixdex/data/dataset_revision.hpp"
#include "mixdex/index/neighbours.hpp"
#include "mixdex/utils/constants.hpp"

namespace mixdex {

/// Local Outlier Factor: compare local reachability density with neighboring densities.
class LOF {
public:
    /// @brief Fits using a Dataset that outlives the model.
    /// @param data Training rows.
    /// @param k Neighbor count in [1, n_rows - 1].
    /// @param method Search implementation.
    /// @param leaf_size Positive tree leaf capacity; unused by exhaustive search.
    /// @throws std::invalid_argument If k or the search configuration is invalid.
    /// @throws std::length_error If the table size overflows or the Dataset revision is exhausted.
    LOF(const Dataset& data,
        int k,
        SearchMethod method = SearchMethod::BallTree,
        int leaf_size = constants::kDefaultLeafSize);

    LOF(const Dataset&&,
        int,
        SearchMethod = SearchMethod::BallTree,
        int = constants::kDefaultLeafSize) = delete;

    /// @brief Fits using a current search built for a Dataset that outlives the model.
    /// @param search Non-null search returning exactly k valid neighbors for each query.
    /// @param k Neighbor count in [1, n_rows - 1].
    /// @throws std::invalid_argument If k, the search or its neighbor count or indices are invalid.
    /// @throws std::length_error If the table size overflows or the Dataset revision is exhausted.
    LOF(std::shared_ptr<const NeighbourSearch> search, int k);

    /// @brief Copies the model.
    /// @param other Source model.
    LOF(const LOF& other) = default;

    /// @brief Transfers the fitted model and leaves the source unfitted.
    /// @param other Source model.
    LOF(LOF&& other) noexcept;

    /// @param other Source model.
    /// @return This model after copying.
    LOF& operator=(const LOF& other);

    /// @brief Transfers the fitted model and leaves the source unfitted.
    /// @param other Source model.
    /// @return This model after the transfer.
    LOF& operator=(LOF&& other) noexcept;

    /// @return The borrowed training dataset.
    const Dataset& dataset() const noexcept {
        return revision_.dataset();
    }

    /// @return The fitted neighbor count, or zero when unfitted.
    int k() const noexcept {
        return k_;
    }

    /// @return Borrowed distances to the kth neighbor in training-row order.
    const std::vector<double>& k_distance() const noexcept {
        return kdist_;
    }

    /// @return Borrowed local reachability densities in training-row order.
    const std::vector<double>& lrd() const noexcept {
        return lrd_;
    }

    /// @return Borrowed LOF scores in training-row order.
    const std::vector<double>& scores() const noexcept {
        return lof_;
    }

    /// @brief Rejects an unfitted model or a changed training dataset.
    /// @throws std::logic_error If the model is unfitted or the Dataset has changed.
    void check_fresh() const;

    /// @brief Scores external rows against the fitted training densities.
    /// @param num Scaled numeric coordinates in row-major order.
    /// @param cat Encoded categories in row-major order.
    /// @param m Number of external rows in both blocks.
    /// @return One score per query row, in input order.
    /// @throws std::invalid_argument If the batch, neighbor count or neighbor indices are invalid.
    /// @throws std::length_error If a query block size overflows.
    /// @throws std::logic_error If the model is unfitted or the training Dataset has changed.
    std::vector<double> score(std::span<const double> num,
                              std::span<const int> cat,
                              std::size_t m) const;

private:
    void fit();
    void swap_storage(LOF& other) noexcept;

    DatasetRevision revision_;
    std::shared_ptr<const NeighbourSearch> search_;
    int k_ = 0;

    // Cached training values in dataset row order.
    std::vector<double> kdist_;
    std::vector<double> lrd_;
    std::vector<double> lof_;
};

}  // namespace mixdex
