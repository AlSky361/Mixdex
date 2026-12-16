/// @file test_strided_span.cpp

#include <algorithm>
#include <array>
#include <iterator>
#include <limits>
#include <ranges>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "mixdex/utils/strided_span.hpp"
#include "test_check.hpp"

namespace {
using mixdex::test::check_throws;

struct ThrowingAssignment {
    ThrowingAssignment& operator=(const ThrowingAssignment&) {
        throw std::runtime_error("assignment failed");
    }
};

static_assert(std::forward_iterator<mixdex::StridedIterator<int>>);
static_assert(std::ranges::forward_range<mixdex::StridedSpan<int>>);
static_assert(!std::contiguous_iterator<mixdex::StridedIterator<int>>);
static_assert(noexcept(std::declval<mixdex::StridedSpan<int>>().copy_to(nullptr)));
static_assert(!noexcept(std::declval<mixdex::StridedSpan<ThrowingAssignment>>().copy_to(nullptr)));

constexpr std::array kRows{1, 2, 3, 4, 5, 6};

mixdex::StridedSpan<int> column() {
    return {kRows.data() + 1, 3, 2};
}

void check_iteration() {
    const auto col = column();
    MIXDEX_CHECK(col.at(0) == 2 && col.at(1) == 5);
    MIXDEX_CHECK(!col.is_contiguous());
    check_throws<std::out_of_range>([&] {
        col.at(2);
    });
    MIXDEX_CHECK(col.to_vector() == std::vector<int>({2, 5}));
    MIXDEX_CHECK(std::distance(col.begin(), col.end()) == 2);
    std::vector<int> found;
    std::ranges::copy(col, std::back_inserter(found));
    MIXDEX_CHECK(found == std::vector<int>({2, 5}));
    auto it = col.begin();
    auto old = it++;
    MIXDEX_CHECK(*old == 2 && *it == 5 && *old.operator->() == 2);
    auto other = col.begin();
    other.stride = 1;
    MIXDEX_CHECK(other != col.begin());
    const mixdex::StridedSpan<int> different_base(kRows.data(), 3, 2);
    MIXDEX_CHECK(different_base.begin() != col.begin());
}

void check_subspan() {
    const auto col = column();
    MIXDEX_CHECK(col.subspan(0, 1).at(0) == 2);

    MIXDEX_CHECK(col.subspan(1, 1).at(0) == 5);
    auto tail = col.subspan(col.size(), 0);
    MIXDEX_CHECK(tail.empty() && tail.data() == col.data() && tail.begin() == tail.end());
    MIXDEX_CHECK(tail.is_contiguous());
    check_throws<std::out_of_range>([&] {
        col.subspan(3, 0);
    });
    check_throws<std::out_of_range>([&] {
        col.subspan(1, 2);
    });
    check_throws<std::out_of_range>([&] {
        col.subspan(1, std::numeric_limits<std::size_t>::max());
    });
}

void check_copy() {
    const auto col = column();
    std::array<int, 4> dest{};
    col.copy_to(std::span<int>(dest), 2);
    MIXDEX_CHECK(dest == std::array<int, 4>{2, 0, 5, 0});
    check_throws<std::out_of_range>([&] {
        col.copy_to(std::span<int>(dest).first(2), 2);
    });
    check_throws<std::out_of_range>([&] {
        col.copy_to(std::span<int>(dest), 0);
    });
    check_throws<std::out_of_range>([&] {
        col.copy_to(std::span<int>(dest), std::numeric_limits<std::size_t>::max());
    });
    check_throws<std::out_of_range>([&] {
        col.copy_to(std::span<int>{});
    });
    col.copy_to(dest.data());
    MIXDEX_CHECK(dest[0] == 2 && dest[1] == 5);

    mixdex::StridedSpan<int> contiguous(kRows.data(), 6);
    MIXDEX_CHECK(contiguous.is_contiguous());
    std::array<int, 12> strided_destination{};
    contiguous.copy_to(std::span<int>(strided_destination), 2);
    for (std::size_t i = 0; i < contiguous.size(); ++i)
    {
        MIXDEX_CHECK(strided_destination[2 * i] == contiguous[i]);
    }
    check_throws<std::out_of_range>([&] {
        contiguous.copy_to(std::span<int>(dest));
    });
    std::array<int, 6> full{};
    contiguous.copy_to(std::span<int>(full));
    MIXDEX_CHECK(std::ranges::equal(full, kRows));
}

void check_empty_span() {
    mixdex::StridedSpan<int> empty;
    MIXDEX_CHECK(empty.begin() == empty.end() && empty.to_vector().empty());
    MIXDEX_CHECK(empty.subspan(0, 0).empty());
    empty.copy_to(nullptr);
    empty.copy_to(std::span<int>{});
    check_throws<std::out_of_range>([&] {
        empty.at(0);
    });
    check_throws<std::out_of_range>([&] {
        empty.subspan(1, 0);
    });
}

void check_throwing_copy() {
    ThrowingAssignment source, target;
    mixdex::StridedSpan<ThrowingAssignment> throwing(&source, 1);
    check_throws<std::runtime_error>([&] {
        throwing.copy_to(&target);
    });
}

}  // namespace

int main() {
    check_iteration();
    check_subspan();
    check_copy();
    check_empty_span();
    check_throwing_copy();
    return 0;
}
