/// @file mreach.ipp
/// @brief Computes mutual reachability from core and pairwise distances.

#pragma once
#include <algorithm>
#include <vector>

#include "mixdex/density/mreach/mreach.hpp"
#include "mixdex/utils/aliases.hpp"

namespace mixdex {

template <typename Metric>
double mreach_distance(const std::vector<double>& core_dist, Idx i, Idx j, Metric metric) {
    double d = metric(i, j);

    return std::max({d, core_dist[i], core_dist[j]});
}

}  // namespace mixdex
