/// @file uf.cpp

#include "mixdex/utils/uf.hpp"

#include <numeric>
#include <stdexcept>
#include <utility>

#include "mixdex/utils/exceptions.hpp"

namespace mixdex {
namespace {
std::size_t checked_size(int n) {
    if (n < 0)
    {
        mixdex::detail::fail<std::invalid_argument>("UF: size must be nonnegative");
    }
    return static_cast<std::size_t>(n);
}
}  // namespace

UF::UF(int n) : parent_(checked_size(n)), size_(parent_.size(), 1), n_comp_(n) {
    std::iota(parent_.begin(), parent_.end(), 0);
}

UF::UF(UF&& other) noexcept {
    swap_storage(other);
}

UF& UF::operator=(const UF& other) {
    UF copy(other);
    swap_storage(copy);
    return *this;
}

UF& UF::operator=(UF&& other) noexcept {
    UF moved(std::move(other));
    swap_storage(moved);
    return *this;
}

void UF::swap_storage(UF& other) noexcept {
    parent_.swap(other.parent_);
    size_.swap(other.size_);
    std::swap(n_comp_, other.n_comp_);
}

int UF::find_compress(int x) noexcept {
    assert_index(x);
    int p = parent_[x];
    while (p != x)
    {
        int gp = parent_[p];
        parent_[x] = gp;
        x = p;
        p = gp;
    }

    return x;
}

int UF::find_root(int x) const noexcept {
    assert_index(x);
    while (parent_[x] != x)
    {
        x = parent_[x];
    }
    return x;
}

void UF::flatten() noexcept {
    for (int x = 0, n = static_cast<int>(parent_.size()); x < n; ++x)
    {
        parent_[x] = find_compress(x);
    }
}

int UF::unite(int a, int b) noexcept {
    a = find_compress(a);
    b = find_compress(b);

    if (a == b)
    {
        return -1;
    }

    if (size_[a] < size_[b])
    {
        std::swap(a, b);
    }

    parent_[b] = a;
    size_[a] += size_[b];
    --n_comp_;
    return a;
}
}  // namespace mixdex
