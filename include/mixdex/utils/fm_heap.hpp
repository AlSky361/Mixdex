/// @file fm_heap.hpp
/// @brief Declares a fixed-capacity nearest-neighbor heap.

#pragma once
#include <cstddef>
#include <utility>
#include <vector>

#include "mixdex/utils/aliases.hpp"

namespace mixdex {

/// @brief Retains the closest entries up to a fixed capacity.
class FixedMaxHeap {
public:
    /// @param capacity Maximum entries to retain; zero disables insertion.
    /// @throws std::length_error If capacity exceeds a buffer limit.
    explicit FixedMaxHeap(std::size_t capacity);

    /// @brief Copies the heap.
    /// @param other Source heap.
    FixedMaxHeap(const FixedMaxHeap& other) = default;

    /// @brief Transfers the heap and leaves the source with zero capacity.
    /// @param other Source heap.
    FixedMaxHeap(FixedMaxHeap&& other) noexcept;

    /// @param other Source heap.
    /// @return This heap after copying.
    FixedMaxHeap& operator=(const FixedMaxHeap& other);

    /// @brief Transfers the heap and leaves the source with zero capacity.
    /// @param other Source heap.
    /// @return This heap after the transfer.
    FixedMaxHeap& operator=(FixedMaxHeap&& other) noexcept;

    /// @brief Retains the candidate if it ranks among the closest entries.
    /// @param distance Nonnegative distance; positive infinity is allowed.
    /// @param index Nonnegative row index used to break distance ties.
    void try_insert(double distance, Idx index);

    /// @return Number of retained entries.
    std::size_t size() const noexcept;

    /// @return Whether the retained count has reached capacity.
    bool full() const noexcept;

    /// @return The pruning cutoff, or positive infinity until full or when empty.
    double max_distance() const noexcept;

    /// @brief Clears the contents after preparing storage; allocation failure preserves them.
    /// @param capacity New logical capacity.
    /// @throws std::length_error If capacity exceeds a buffer limit.
    void reset(std::size_t capacity);

    /// @return The farthest retained distance, or zero when empty.
    double farthest() const noexcept;

    /// @return Pairs of row index and distance, ordered by distance then index.
    std::vector<std::pair<int, double>> sorted() const;

private:
    std::size_t capacity_ = 0;
    std::size_t size_ = 0;
    std::vector<double> distances_;
    std::vector<int> indices_;

    void sift_down(std::size_t i) noexcept;
    void build_heap() noexcept;
    void swap_storage(FixedMaxHeap& other) noexcept;
};

}  // namespace mixdex
