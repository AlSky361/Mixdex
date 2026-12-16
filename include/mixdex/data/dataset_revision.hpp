/// @file dataset_revision.hpp
/// @brief Declares a revision guard for models borrowing a dataset.

#pragma once

#include <cstdint>

namespace mixdex {

class Dataset;

/// @brief Captures one revision of a borrowed dataset at a stable address.
class DatasetRevision {
public:
    /// @param data Dataset that outlives the guard and all its copies.
    /// @throws std::length_error If the revision counter is exhausted.
    explicit DatasetRevision(const Dataset& data);

    DatasetRevision(const Dataset&&) = delete;

    /// @return The original dataset, even after its revision changes.
    const Dataset& dataset() const noexcept {
        return *data_;
    }

    /// @param message Diagnostic identifying the stale model.
    /// @throws std::logic_error If the dataset has changed.
    void require_current(const char* message) const;

private:
    const Dataset* data_;
    std::uint64_t value_;
};

}  // namespace mixdex
