/// @file knn_classifier.hpp
/// @brief Declares nearest-neighbor classification.

#pragma once
#include <cstddef>
#include <span>
#include <vector>

#include "mixdex/data/dataset.hpp"
#include "mixdex/index/neighbours.hpp"
#include "mixdex/utils/constants.hpp"

namespace mixdex {

using constants::kUnlabeled;

/// @brief Fills unlabeled rows by voting among labeled neighbors.
/// @param search Neighbor search over the labeled reference dataset.
/// @param labels One nonnegative label or kUnlabeled per reference row; at least one label is
/// required.
/// @param k Positive maximum number of labeled neighbors to vote.
/// @param distance_weighted Use inverse distance, with near-zero distances taking precedence.
/// @return Labels in input order; ties favor the smallest label. A query with no labeled
/// neighbors returned by the search has label kUnlabeled.
/// @throws std::invalid_argument If k, the labels or a returned row index is invalid.
std::vector<int> knn_classify(const NeighbourSearch& search,
                              const std::vector<int>& labels,
                              int k,
                              bool distance_weighted = false);

/// @brief Fills unlabeled rows by voting among labeled neighbors.
/// @param data Prepared reference dataset.
/// @param labels One nonnegative label or kUnlabeled per reference row; at least one label is
/// required.
/// @param k Positive maximum number of labeled neighbors to vote.
/// @param distance_weighted Use inverse distance, with near-zero distances taking precedence.
/// @param method Search implementation.
/// @param leaf_size Positive tree leaf capacity; unused by exhaustive search.
/// @return Labels in input order; vote ties favor the smallest label.
/// @throws std::invalid_argument If k, the labels or the search configuration is invalid.
std::vector<int> knn_classify(const Dataset& data,
                              const std::vector<int>& labels,
                              int k,
                              bool distance_weighted = false,
                              SearchMethod method = SearchMethod::BallTree,
                              int leaf_size = constants::kDefaultLeafSize);

/// @brief Predicts a label for each external row.
/// @param search Neighbor search over the labeled reference dataset.
/// @param labels One nonnegative label or kUnlabeled per reference row; at least one label is
/// required.
/// @param num Scaled numeric queries in row-major order.
/// @param cat Encoded categorical queries in row-major order.
/// @param m Number of external rows.
/// @param k Positive maximum number of labeled neighbors to vote.
/// @param distance_weighted Use inverse distance, with near-zero distances taking precedence.
/// @return Labels in input order; ties favor the smallest label. A query with no labeled
/// neighbors returned by the search has label kUnlabeled.
/// @throws std::invalid_argument If k, labels, batch or a returned row index is invalid.
/// @throws std::length_error If a query block size overflows.
std::vector<int> knn_predict(const NeighbourSearch& search,
                             const std::vector<int>& labels,
                             std::span<const double> num,
                             std::span<const int> cat,
                             std::size_t m,
                             int k,
                             bool distance_weighted = false);

/// @brief Predicts a label for each external row.
/// @param data Prepared reference dataset.
/// @param labels One nonnegative label or kUnlabeled per reference row; at least one label is
/// required.
/// @param num Scaled numeric queries in row-major order.
/// @param cat Encoded categorical queries in row-major order.
/// @param m Number of external rows.
/// @param k Positive maximum number of labeled neighbors to vote.
/// @param distance_weighted Use inverse distance, with near-zero distances taking precedence.
/// @param method Search implementation.
/// @param leaf_size Positive tree leaf capacity; unused by exhaustive search.
/// @return Labels in input order; vote ties favor the smallest label.
/// @throws std::invalid_argument If k, labels, batch or search configuration is invalid.
/// @throws std::length_error If a query block size overflows.
std::vector<int> knn_predict(const Dataset& data,
                             const std::vector<int>& labels,
                             std::span<const double> num,
                             std::span<const int> cat,
                             std::size_t m,
                             int k,
                             bool distance_weighted = false,
                             SearchMethod method = SearchMethod::BallTree,
                             int leaf_size = constants::kDefaultLeafSize);

}  // namespace mixdex
