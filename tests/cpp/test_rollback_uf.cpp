/// @file test_rollback_uf.cpp

// Rollback restores checkpoint state; compare merge decisions with reference UF.
#include <random>
#include <span>
#include <utility>
#include <vector>

#include "mixdex/utils/rollback_uf.hpp"
#include "mixdex/utils/uf.hpp"
#include "test_check.hpp"

using namespace mixdex;

namespace {

constexpr int kItemCount = 300;

void check_same_partition(const RollbackUF& uf, UF& ref, int n, std::mt19937& rng) {
    std::uniform_int_distribution<int> pick(0, n - 1);
    for (int t = 0; t < 1500; ++t)
    {
        const int x = pick(rng), y = pick(rng);
        MIXDEX_CHECK((uf.find_root(x) == uf.find_root(y)) ==
                     (ref.find_compress(x) == ref.find_compress(y)));
    }
}

UF replay(std::span<const std::pair<int, int>> operations) {
    UF reference(kItemCount);
    for (const auto& [a, b] : operations)
    {
        reference.unite(a, b);
    }
    return reference;
}

void check_trial(std::mt19937& rng) {
    std::uniform_int_distribution<int> pick(0, kItemCount - 1);
    RollbackUF uf(kItemCount);
    std::vector<std::pair<int, int>> ops;

    struct Snap {
        std::size_t log_size;
        std::size_t ops_len;
    };

    std::vector<Snap> snaps;

    for (int t = 0; t < 250; ++t)
    {
        if (t % 25 == 0)
        {
            snaps.push_back({uf.snapshot(), ops.size()});
        }
        const int a = pick(rng), b = pick(rng);
        UF probe = replay(ops);
        const bool merged = uf.unite(a, b);
        MIXDEX_CHECK(merged == (probe.unite(a, b) != -1));
        ops.push_back({a, b});
    }

    // Roll back to a random checkpoint, then continue merging.
    const Snap s = snaps[static_cast<std::size_t>(pick(rng)) % snaps.size()];
    uf.rollback_to(s.log_size);
    ops.resize(s.ops_len);
    MIXDEX_CHECK(uf.snapshot() == s.log_size);

    UF ref = replay(ops);
    check_same_partition(uf, ref, kItemCount, rng);

    for (int t = 0; t < 60; ++t)
    {
        const int a = pick(rng), b = pick(rng);
        const bool merged = uf.unite(a, b);
        MIXDEX_CHECK(merged == (ref.unite(a, b) != -1));
    }
    check_same_partition(uf, ref, kItemCount, rng);

    uf.rollback_to(0);
    UF fresh(kItemCount);
    check_same_partition(uf, fresh, kItemCount, rng);
}

void check_random_trials() {
    std::mt19937 rng(11);
    for (int trial = 0; trial < 40; ++trial)
    {
        check_trial(rng);
    }
}

}  // namespace

int main() {
    check_random_trials();
    return 0;
}
