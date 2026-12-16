/// @file strided_span.hpp
/// @brief Provides non-owning strided views and iterators.

#pragma once

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <memory>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "mixdex/utils/exceptions.hpp"

namespace mixdex {

/// @brief Traverses a strided view as a read-only forward iterator.
/// The source buffer must outlive the iterator.
template <class T>
struct StridedIterator {
    using value_type = std::remove_cv_t<T>;  ///< Unqualified element type for iterator traits.
    using difference_type = std::ptrdiff_t;  ///< Signed logical distance type.
    using reference = const T&;              ///< Read-only reference into the source.
    using iterator_category = std::forward_iterator_tag;  ///< Legacy multipass category.
    using iterator_concept = std::forward_iterator_tag;   ///< Multipass concept for ranges.

    const T* pointer{nullptr};  ///< Base of the source buffer.
    std::size_t stride{0};      ///< Step measured in source elements.
    std::size_t position{0};    ///< Logical index before scaling by stride.

    constexpr StridedIterator() noexcept = default;

    /// @param ptr Base of the source buffer.
    /// @param step Stride in elements.
    /// @param index Logical position; the end position is not dereferenceable.
    constexpr StridedIterator(const T* ptr, std::size_t step, std::size_t index = 0) noexcept :
        pointer(ptr), stride(step), position(index) {
    }

    /// @pre The current position is dereferenceable.
    /// @return Read-only reference to the current element.
    constexpr const T& operator*() const noexcept {
        return pointer[position * stride];
    }

    /// @pre The current position is dereferenceable.
    /// @return Address of the current element in the source buffer.
    constexpr const T* operator->() const noexcept {
        return std::addressof(**this);
    }

    /// @return A copy of the position before advancing one element.
    constexpr StridedIterator operator++(int) noexcept {
        auto previous = *this;
        ++*this;
        return previous;
    }

    /// @return This iterator after advancing one logical element.
    constexpr StridedIterator& operator++() noexcept {
        ++position;
        return *this;
    }

    /// @param other Iterator to compare.
    /// @return Whether the base, stride or logical position differs.
    constexpr bool operator!=(const StridedIterator& other) const noexcept {
        return !(*this == other);
    }

    /// @param other Iterator to compare.
    /// @return Whether the base, stride and logical position match.
    constexpr bool operator==(const StridedIterator& other) const noexcept {
        return pointer == other.pointer && stride == other.stride && position == other.position;
    }
};

/// @brief Borrows elements at pointer[i * stride] without owning their storage.
/// The source buffer must outlive the view.
template <class T>
struct StridedSpan {
    const T* pointer{nullptr};  ///< Start of the borrowed storage.
    std::size_t stride{0};      ///< Step measured in source elements.
    std::size_t length{0};      ///< Number of logical elements in the view.

    constexpr StridedSpan() noexcept = default;

    /// @param ptr Base of the readable buffer.
    /// @param step Stride in elements.
    /// @param count Number of logical elements; every accessed offset must fit in the buffer.
    constexpr StridedSpan(const T* ptr, std::size_t step, std::size_t count) noexcept :
        pointer(ptr), stride(step), length(count) {
    }

    /// @param ptr Base of the readable buffer.
    /// @param count Number of contiguous elements.
    constexpr StridedSpan(const T* ptr, std::size_t count) noexcept :
        pointer(ptr), stride(1), length(count) {
    }

    /// @param i Logical index less than size().
    /// @return The borrowed element at that index.
    constexpr const T& operator[](std::size_t i) const noexcept {
        return pointer[i * stride];
    }

    /// @param i Logical index.
    /// @return The borrowed element at that index.
    /// @throws std::out_of_range If i is at or beyond size().
    constexpr const T& at(std::size_t i) const {
        if (i >= length)
        {
            mixdex::detail::fail<std::out_of_range>("strided view index out of range");
        }
        return (*this)[i];
    }

    /// @return An owning copy in logical order.
    std::vector<T> to_vector() const {
        return {begin(), end()};
    }

    /// @brief Copies to a caller-provided buffer without checking its extent.
    /// @param dest Writable storage disjoint from the source.
    /// @param dest_stride Destination stride in elements.
    constexpr void copy_to(T* dest, std::size_t dest_stride = 1) const
        noexcept(std::is_nothrow_copy_assignable_v<T>) {
        if (length == 0)
        {
            return;
        }
        if (stride == 1 && dest_stride == 1)
        {
            std::copy(pointer, pointer + length, dest);
        }
        else
        {
            for (std::size_t i = 0; i < length; ++i)
            {
                dest[i * dest_stride] = pointer[i * stride];
            }
        }
    }

    /// @brief Copies to a bounded buffer after checking its extent.
    /// @param dest Writable storage disjoint from the source.
    /// @param dest_stride Positive destination stride in elements for a nonempty copy.
    /// @throws std::out_of_range If a nonempty copy does not fit or has zero destination stride.
    constexpr void copy_to(std::span<T> dest, std::size_t dest_stride = 1) const {
        if (length == 0)
        {
            return;
        }
        if (dest.empty() || dest_stride == 0 || length - 1 > (dest.size() - 1) / dest_stride)
        {
            mixdex::detail::fail<std::out_of_range>(
                "strided copy destination is too small or has zero stride");
        }
        copy_to(dest.data(), dest_stride);
    }

    /// @param offset Start in logical elements.
    /// @param count Number of logical elements.
    /// @return A view of the same buffer with the same stride.
    /// @throws std::out_of_range If the selected range exceeds the view.
    constexpr StridedSpan subspan(std::size_t offset, std::size_t count) const {
        if (offset > length || count > length - offset)
        {
            mixdex::detail::fail<std::out_of_range>("strided subspan out of range");
        }
        // Empty slices retain the base pointer; their logical end may exceed the buffer.
        if (count == 0 || offset == 0)
        {
            return {pointer, stride, count};
        }
        return {pointer + offset * stride, stride, count};
    }

    /// @return Whether the stride is one or the view has at most one element.
    constexpr bool is_contiguous() const noexcept {
        return length <= 1 || stride == 1;
    }

    /// @return Iterator at the first logical position.
    constexpr StridedIterator<T> begin() const noexcept {
        return {pointer, stride};
    }

    /// @return Past-the-end iterator represented by position size().
    constexpr StridedIterator<T> end() const noexcept {
        return {pointer, stride, length};
    }

    /// @return Whether the view has zero logical elements.
    constexpr bool empty() const noexcept {
        return length == 0;
    }

    /// @return Number of elements visited at the configured stride.
    constexpr std::size_t size() const noexcept {
        return this->length;
    }

    /// @return The base pointer. For an empty view it can be null or refer to the original buffer.
    constexpr const T* data() const noexcept {
        return pointer;
    }

    /// @return Whether the view has a non-null base and at least one element.
    constexpr explicit operator bool() const noexcept {
        return pointer != nullptr && length > 0;
    }
};

}  // namespace mixdex
