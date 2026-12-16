/// @file mst_compare.cpp

#include "mixdex/mst/mst_compare.hpp"

#include <algorithm>
#include <cstdint>
#include <unordered_set>

#include "mixdex/utils/constants.hpp"

namespace mixdex {

namespace {
std::uint64_t edge_key(const Edge& edge) noexcept {
    const auto [first, second] = std::minmax(edge.u, edge.v);
    return (std::uint64_t{static_cast<std::uint32_t>(first)} << constants::kPairHashShift) |
           static_cast<std::uint32_t>(second);
}
}  // namespace

double mst_edge_recall(const std::vector<Edge>& candidate, const std::vector<Edge>& reference) {
    if (reference.empty())
    {
        return 0.0;
    }

    std::unordered_set<std::uint64_t> remaining;
    remaining.reserve(reference.size());
    for (const Edge& edge : reference)
    {
        remaining.insert(edge_key(edge));
    }

    const auto reference_count = remaining.size();
    for (const Edge& edge : candidate)
    {
        remaining.erase(edge_key(edge));
    }

    const auto matched = reference_count - remaining.size();
    return static_cast<double>(matched) / static_cast<double>(reference_count);
}

}  // namespace mixdex
