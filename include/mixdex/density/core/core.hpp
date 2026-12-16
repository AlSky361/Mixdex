/// @file core.hpp
/// @brief Declares core distance calculations.

#pragma once
#include <vector>

namespace mixdex {

/// @brief Computes the distance to the last available neighbor up to rank m_pts - 1.
/// @param search Neighbor search over the indexed rows.
/// @param m_pts Positive neighborhood size including the row itself; one gives zero.
/// @return Core distances in indexed-row order.
/// @throws std::invalid_argument If m_pts is less than one.
template <typename Search>
std::vector<double> core_distances(const Search& search, int m_pts);

}  // namespace mixdex

#include "mixdex/density/core/core.ipp"
