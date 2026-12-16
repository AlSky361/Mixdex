/// @file synthetic.hpp
/// @brief Declares synthetic mixed data generation.

#pragma once
#include <cstdint>
#include <vector>

#include "mixdex/data/dataset.hpp"

namespace mixdex {

/// @brief Configures the generated mixed dataset.
struct SyntheticParams {
    std::size_t n = 300;      ///< Number of rows.
    std::size_t d_num = 2;    ///< Numeric count, or the feature count when p_cat equals one.
    int n_clusters = 3;       ///< Number of nonempty source clusters in [1, n].
    double separation = 2.0;  ///< Numeric separation factor in units of cluster_std.
    double cat_separation =
        -1.0;             ///< Latent categorical separation; negative values reuse separation.
    double p_cat = 0.0;   ///< Target categorical fraction in [0, 1]; counts are rounded.
    int cardinality = 4;  ///< Number of categorical bins per feature.
    double cluster_density =
        1.0;  ///< Above one, clamp floor(n / cluster_density) to [1, n - n_clusters + 1].
    double elongation = 1.0;   ///< Multiplier for spread along the first numeric axis.
    double cluster_std = 0.3;  ///< Finite positive Gaussian standard deviation.
    std::uint64_t seed = 0;    ///< Seed of the random number generator.
};

/// @brief Returns generated features and source cluster labels.
struct SyntheticResult {
    Dataset dataset;               ///< Generated feature rows.
    std::vector<int> true_labels;  ///< Source cluster indices in generated row order.
};

/// @brief Samples Gaussian coordinates and bins categorical latent values.
/// @param params Dimensions and sampling settings.
/// @return Generated rows and their source cluster indices.
/// @throws std::invalid_argument For invalid parameters or rows rejected by strict Dataset
/// validation.
/// @throws std::length_error If the requested dimensions exceed the supported range.
/// @throws std::overflow_error If a sampled coordinate is not finite.
SyntheticResult make_synthetic(const SyntheticParams& params);

}  // namespace mixdex
