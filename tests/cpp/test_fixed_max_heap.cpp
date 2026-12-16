/// @file test_fixed_max_heap.cpp

#include <algorithm>
#include <cstddef>
#include <limits>
#include <new>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "allocation_failure.hpp"
#include "mixdex/utils/fm_heap.hpp"
#include "test_check.hpp"

namespace {
using mixdex::test::check_throws;
#ifndef MIXDEX_TEST_TSAN
using mixdex::test::allocations_before_failure;
#endif

using Entry = std::pair<int, double>;

bool closer(const Entry& a, const Entry& b) {
    return a.second < b.second || (a.second == b.second && a.first < b.first);
}

void check_selection() {
    std::mt19937 random(361);
    const double inf = std::numeric_limits<double>::infinity();
    for (std::size_t capacity : {0, 1, 2, 7, 20})
    {
        mixdex::FixedMaxHeap heap(capacity);
        std::vector<Entry> reference;
        MIXDEX_CHECK(heap.size() == 0 && heap.max_distance() == inf && heap.farthest() == 0);
        for (int i = 0; i < 300; ++i)
        {
            const double distance = random() % 13 == 0 ? inf : static_cast<double>(random() % 11);
            heap.try_insert(distance, i);
            reference.emplace_back(i, distance);
            std::sort(reference.begin(), reference.end(), closer);
            if (reference.size() > capacity)
            {
                reference.resize(capacity);
            }
            MIXDEX_CHECK(heap.sorted() == reference);
            MIXDEX_CHECK(heap.size() == reference.size());
            MIXDEX_CHECK(heap.full() == (reference.size() == capacity));
            MIXDEX_CHECK(heap.farthest() == (reference.empty() ? 0 : reference.back().second));
            MIXDEX_CHECK(heap.max_distance() ==
                         (reference.empty() || !heap.full() ? inf : reference.back().second));
        }
        for (std::size_t next : {3, 0, 8, 2, 2})
        {
            heap.reset(next);
            MIXDEX_CHECK(heap.size() == 0 && heap.sorted().empty());
            MIXDEX_CHECK(heap.full() == (next == 0));
            MIXDEX_CHECK(heap.max_distance() == inf && heap.farthest() == 0);
            heap.try_insert(3, 1);
            MIXDEX_CHECK(heap.size() == (next == 0 ? 0u : 1u));
        }
    }
    mixdex::FixedMaxHeap tied(2);
    tied.try_insert(5, 9);
    tied.try_insert(5, 8);
    tied.try_insert(5, 1);
    MIXDEX_CHECK(tied.sorted() == std::vector<Entry>{{1, 5}, {8, 5}});
}

void check_storage_contracts() {
    mixdex::FixedMaxHeap heap(2);
    heap.try_insert(1, 0);
    heap.try_insert(2, 1);
    check_throws<std::length_error>([&] {
        heap.reset(std::numeric_limits<std::size_t>::max());
    });
    MIXDEX_CHECK(heap.size() == 2 && heap.full() && heap.max_distance() == 2);
    heap.try_insert(0, 2);
    MIXDEX_CHECK(heap.sorted() == std::vector<Entry>{{2, 0}, {0, 1}});
    check_throws<std::length_error>([] {
        mixdex::FixedMaxHeap oversized(std::numeric_limits<std::size_t>::max());
    });
}

#ifndef MIXDEX_TEST_TSAN
void check_allocation_failures() {
    for (int fail_after : {0, 1})
    {
        mixdex::test::check_allocation_failure(fail_after, [] {
            mixdex::FixedMaxHeap heap(4);
        });

        mixdex::FixedMaxHeap heap(4);
        for (int i = 0; i < 4; ++i)
        {
            heap.try_insert(i + 2, i);
        }
        const auto before = heap.sorted();
        mixdex::test::check_allocation_failure(fail_after, [&] {
            heap.reset(64);
        });
        MIXDEX_CHECK(heap.sorted() == before && heap.size() == 4 && heap.full());
        MIXDEX_CHECK(heap.max_distance() == 5 && heap.farthest() == 5);
        heap.try_insert(1, 9);
        MIXDEX_CHECK(heap.sorted() == std::vector<Entry>{{9, 1}, {0, 2}, {1, 3}, {2, 4}});
        heap.reset(64);
        MIXDEX_CHECK(heap.size() == 0 && !heap.full());
    }

    mixdex::FixedMaxHeap growing(4);
    growing.reset(5);
    allocations_before_failure = 0;
    growing.reset(6);  // Geometric growth leaves room without another allocation.
    MIXDEX_CHECK(allocations_before_failure == 0);
    allocations_before_failure = -1;
    MIXDEX_CHECK(growing.size() == 0 && !growing.full());
}
#endif
}  // namespace

static_assert(!noexcept(mixdex::FixedMaxHeap(1)));

int main() {
    check_selection();
    check_storage_contracts();
#ifndef MIXDEX_TEST_TSAN
    check_allocation_failures();
#endif
    return 0;
}
