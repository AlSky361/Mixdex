/// @file test_uf.cpp

// Compare read-only roots, compression and flattening; verify concurrent reads.
#include <algorithm>
#include <numeric>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "allocation_failure.hpp"
#include "mixdex/utils/parallel.hpp"
#include "mixdex/utils/uf.hpp"
#include "mixdex/utils/uf_members.hpp"
#include "test_check.hpp"

namespace {

using namespace mixdex;
using mixdex::test::check_throws;

void check_contracts() {
    check_throws<std::invalid_argument>([] {
        UF invalid(-1);
    });
    UF empty(0);
    MIXDEX_CHECK(empty.n_comp() == 0);
    empty.flatten();
    UF one(1);
    MIXDEX_CHECK(one.find_root(0) == 0 && one.find_compress(0) == 0);
    MIXDEX_CHECK(one.same(0, 0) && one.unite(0, 0) == -1 && one.n_comp() == 1);
}

void check_independent_partition() {
    constexpr int kItemCount = 24;
    UF uf(kItemCount);
    std::vector<int> labels(kItemCount);
    std::iota(labels.begin(), labels.end(), 0);
    std::mt19937 random(361);
    std::uniform_int_distribution<int> pick(0, kItemCount - 1);
    int components = kItemCount;
    for (int step = 0; step < 300; ++step)
    {
        const int a = pick(random), b = pick(random);
        const int previous = labels[b], replacement = labels[a];
        const bool distinct = previous != replacement;
        const int result = uf.unite(a, b);
        MIXDEX_CHECK((result != -1) == distinct);
        if (distinct)
        {
            std::replace(labels.begin(), labels.end(), previous, replacement);
            --components;
            MIXDEX_CHECK(result == uf.find_root(a) && result == uf.find_root(b));
        }
        MIXDEX_CHECK(uf.n_comp() == components);
        if (step % 7 == 0)
        {
            uf.flatten();
        }
        for (int i = 0; i < kItemCount; ++i)
        {
            for (int j = 0; j < kItemCount; ++j)
            {
                MIXDEX_CHECK(uf.same(i, j) == (labels[i] == labels[j]));
            }
        }
    }
}

static_assert(!std::is_convertible_v<UFMembers&, UF&>);

void check_member_lists() {
    UFMembers components(5);
    MIXDEX_CHECK(components.unite(0, 1) == 0);
    MIXDEX_CHECK(components.unite(3, 2) == 3);
#ifndef MIXDEX_TEST_TSAN
    mixdex::test::check_allocation_failure(0, [&] {
        components.unite(3, 0);
    });
    MIXDEX_CHECK(!components.same(3, 0) && components.n_comp() == 3);
    MIXDEX_CHECK(components.members_of(3) == std::vector<int>({3, 2}));
    MIXDEX_CHECK(components.members_of(0) == std::vector<int>({0, 1}));
#endif
    MIXDEX_CHECK(components.unite(3, 0) == 3);
    MIXDEX_CHECK(components.unite(1, 2) == 3);
    MIXDEX_CHECK(components.n_comp() == 2 && components.size_of(2) == 4);
    MIXDEX_CHECK(components.members_of(1) == std::vector<int>({3, 2, 0, 1}));
    MIXDEX_CHECK(components.members_of(4) == std::vector<int>{4});
    MIXDEX_CHECK(components.unite(4, 1) == 3);
    MIXDEX_CHECK(components.members_of(4) == std::vector<int>({3, 2, 0, 1, 4}));
}

template <class Partition>
void check_partition_move() {
    Partition source(3);
    source.unite(0, 1);
    Partition moved(std::move(source));
    MIXDEX_CHECK(source.n_comp() == 0);
    MIXDEX_CHECK(moved.n_comp() == 2 && moved.same(0, 1));
    source = moved;
    MIXDEX_CHECK(source.n_comp() == 2 && source.same(0, 1));
    source = std::move(moved);
    MIXDEX_CHECK(moved.n_comp() == 0 && source.n_comp() == 2);
    auto* alias = &source;
    source = std::move(*alias);
    MIXDEX_CHECK(source.n_comp() == 2 && source.same(0, 1));
    if constexpr (std::is_same_v<Partition, UFMembers>)
    {
        MIXDEX_CHECK(source.size_of(0) == 2 && source.members_of(0).size() == 2);
    }
}

void check_flatten_and_parallel_reads() {
    constexpr int kItemCount = 5000;
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> pick(0, kItemCount - 1);

    UF uf(kItemCount);
    UF ref(kItemCount);  // Reference uses the same merges and compressed roots.
    for (int t = 0; t < 4000; ++t)
    {
        const int a = pick(rng), b = pick(rng);
        uf.unite(a, b);
        ref.unite(a, b);
    }

    // Read-only roots must match the reference before flattening.
    std::vector<int> expect(kItemCount);
    for (int x = 0; x < kItemCount; ++x)
    {
        expect[x] = ref.find_compress(x);
    }
    for (int x = 0; x < kItemCount; ++x)
    {
        MIXDEX_CHECK(uf.find_root(x) == expect[x]);
    }

    // Flattening preserves roots and makes subsequent lookup direct.
    uf.flatten();
    for (int x = 0; x < kItemCount; ++x)
    {
        MIXDEX_CHECK(uf.find_root(x) == expect[x]);
    }

    // Concurrent readers must observe the same roots.
    std::vector<int> got(kItemCount, -1);
    const UF& cuf = uf;
    parallel_for<Schedule::Dynamic>(kItemCount, [&](int x) {
        got[x] = cuf.find_root(x);
    });
    for (int x = 0; x < kItemCount; ++x)
    {
        MIXDEX_CHECK(got[x] == expect[x]);
    }
}

}  // namespace

int main() {
    check_partition_move<UF>();
    check_partition_move<UFMembers>();
    check_contracts();
    check_independent_partition();
    check_member_lists();
    check_flatten_and_parallel_reads();
    return 0;
}
