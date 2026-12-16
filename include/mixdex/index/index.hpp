/// @file index.hpp
/// @brief Declares the neighbor index interface.

#pragma once
#include <memory>

#include "mixdex/data/dataset.hpp"
#include "mixdex/data/dataset_revision.hpp"
#include "mixdex/index/neighbours.hpp"
#include "mixdex/utils/constants.hpp"

namespace mixdex {

/// Borrow Dataset storage: keep it alive and rebuild when its representation changes.
class Index {
public:
    /// @brief Builds an index borrowing the supplied dataset.
    /// @param data Dataset that outlives the index.
    /// @param method Search implementation.
    /// @param leaf_size Positive leaf capacity for the tree implementation.
    /// @throws std::invalid_argument If the method or BallTree leaf size is invalid.
    /// @throws std::length_error If the Dataset revision counter is exhausted.
    explicit Index(const Dataset& data,
                   SearchMethod method = SearchMethod::BallTree,
                   int leaf_size = constants::kDefaultLeafSize);

    Index(const Dataset&&,
          SearchMethod = SearchMethod::BallTree,
          int = constants::kDefaultLeafSize) = delete;

    /// @brief Copies the handle and shares the search, including when copied from an rvalue.
    /// @param other Source index.
    Index(const Index& other) noexcept = default;

    /// @param other Index whose search is shared.
    /// @return This index after copying.
    Index& operator=(const Index& other) noexcept = default;

    /// @brief Borrows the search after checking the Dataset revision.
    /// @return Reference valid while the index or a shared handle keeps the search alive.
    /// @throws std::logic_error If the Dataset has changed.
    const NeighbourSearch& search() const {
        check_fresh();
        return *search_;
    }

    /// @brief Shares ownership of the search after checking the Dataset revision.
    /// @pre Keep the Dataset alive and unchanged while using the returned handle.
    /// @throws std::logic_error If the Dataset has changed.
    /// @return A shared handle to the search; the dataset is still borrowed.
    std::shared_ptr<const NeighbourSearch> shared() const {
        check_fresh();
        return search_;
    }

    /// @return The dataset borrowed by the index.
    const Dataset& dataset() const noexcept {
        return revision_.dataset();
    }

    /// @return The search implementation selected at construction.
    SearchMethod method() const noexcept {
        return method_;
    }

    /// @return The configured leaf capacity; exhaustive search ignores it.
    int leaf_size() const noexcept {
        return leaf_size_;
    }

    /// @return The number of indexed rows.
    int n_rows() const noexcept {
        return search_->n_rows();
    }

    /// @brief Rejects a search if the Dataset revision has changed.
    /// @throws std::logic_error If the Dataset has changed.
    void check_fresh() const;

private:
    DatasetRevision revision_;
    SearchMethod method_;
    int leaf_size_;
    std::shared_ptr<const NeighbourSearch> search_;
};

}  // namespace mixdex
