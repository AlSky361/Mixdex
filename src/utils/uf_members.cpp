/// @file uf_members.cpp

#include "mixdex/utils/uf_members.hpp"

#include <utility>

#include "mixdex/utils/aliases.hpp"
#include "reserve_growth.hpp"

namespace mixdex {

UFMembers::UFMembers(int n) : UF(n), members_(n) {
    for (Idx i = 0; i < n; ++i)
    {
        members_[i] = {i};
    }
}

UFMembers::UFMembers(UFMembers&& other) noexcept : UF(std::move(other)) {
    members_.swap(other.members_);
}

UFMembers& UFMembers::operator=(const UFMembers& other) {
    UFMembers copy(other);
    return *this = std::move(copy);
}

UFMembers& UFMembers::operator=(UFMembers&& other) noexcept {
    UFMembers moved(std::move(other));
    UF::operator=(std::move(moved));
    members_.swap(moved.members_);
    return *this;
}

int UFMembers::unite(int a, int b) {
    a = find_compress(a);
    b = find_compress(b);

    if (a == b)
    {
        return a;
    }

    if (size_[a] < size_[b])
    {
        std::swap(a, b);
    }

    auto& members = members_[a];
    detail::reserve_growth(members, members.size() + members_[b].size());
    members.insert(members.end(), members_[b].begin(), members_[b].end());
    members_[b].clear();
    return UF::unite(a, b);
}

int UFMembers::size_of(int x) noexcept {
    return size_[find_compress(x)];
}

const std::vector<int>& UFMembers::members_of(int x) noexcept {
    return members_[find_compress(x)];
}

}  // namespace mixdex
