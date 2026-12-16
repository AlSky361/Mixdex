/// @file neighbours.hpp
/// @brief Declares common neighbor search contracts.

#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mixdex/data/dataset.hpp"
#include "mixdex/utils/aliases.hpp"
#include "mixdex/utils/checked_arithmetic.hpp"
#include "mixdex/utils/exceptions.hpp"
#include "mixdex/utils/numeric_validation.hpp"
#include "mixdex/utils/parallel.hpp"

namespace mixdex {

/// @brief Selects the neighbor search implementation.
enum class SearchMethod {
    BallTree,
    BruteForce
};

/// @brief Selects the distance used by a search.
enum class MetricType {
    Composite,
    MReach
};

/// @param k Neighbor count.
/// @throws std::invalid_argument If k is less than one.
inline void check_k(int k) {
    if (k < 1)
    {
        mixdex::detail::fail<std::invalid_argument>("k must be >= 1");
    }
}

/// @param r Radius to validate.
/// @throws std::invalid_argument If r is NaN.
inline void check_radius(double r) {
    if (std::isnan(r))
    {
        mixdex::detail::fail<std::invalid_argument>("radius must not be NaN");
    }
}

/// @param[in,out] v Index-distance pairs, ordered in place by distance then index.
inline void sort_neighbours(std::vector<std::pair<int, double>>& v) {
    std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
        return a.second < b.second || (a.second == b.second && a.first < b.first);
    });
}

namespace detail {

/// @param row Candidate row index.
/// @param count Number of rows in the target buffer.
/// @param message Diagnostic for the calling algorithm.
/// @return The validated row index.
/// @throws std::invalid_argument If the row is outside the buffer.
inline int checked_row_index(Idx row, std::size_t count, const char* message) {
    if (row < 0 || static_cast<std::size_t>(row) >= count)
    {
        mixdex::detail::fail<std::invalid_argument>(message);
    }
    return row;
}

/// @brief Validates the batch once and maps its rows in parallel.
/// @param search Search supplying the query schema.
/// @param num Row-major numeric block.
/// @param cat Row-major categorical block.
/// @param m Query count.
/// @param evaluate Thread-safe operation on a borrowed row.
/// @return Results in input order.
/// @throws std::invalid_argument If the batch fails validation.
/// @throws std::length_error If a block size overflows.
template <class Result, class Search, class Evaluate>
std::vector<Result> map_query_batch(const Search& search,
                                    std::span<const double> num,
                                    std::span<const int> cat,
                                    std::size_t m,
                                    Evaluate&& evaluate) {
    search.validate_batch(num, cat, m);
    const std::size_t nn = search.dataset().n_num();
    const std::size_t nc = search.dataset().n_cat();
    std::vector<Result> out(m);
    parallel_for(m, [&](long long i) {
        const auto row = static_cast<std::size_t>(i);
        out[row] = evaluate(RowView{num.subspan(row * nn, nn), cat.subspan(row * nc, nc)});
    });
    return out;
}

}  // namespace detail

/// @brief Shared query interface; external rows must use the indexed schema and transform.
class NeighbourSearch {
public:
    virtual ~NeighbourSearch() = default;

    /// @brief Finds eligible neighbors, sorted by distance and row index.
    /// @param q External query in the dataset's schema and scale.
    /// @param k Positive maximum number of neighbors.
    /// @param active One byte per indexed row; zero disables the row.
    /// @param excluded Sorted row positions to skip.
    /// @pre The mask is immutable during the query.
    /// @return Up to k pairs of row index and distance.
    /// @throws std::invalid_argument If the query, k or filter is invalid.
    virtual std::vector<std::pair<int, double>> knn_filtered(
        const RowView& q,
        int k,
        std::span<const unsigned char> active,
        std::span<const int> excluded = {}) const;

    /// @brief Finds stored neighbors excluding the query row.
    /// @param query_idx Row position in the dataset.
    /// @param k Positive maximum number of neighbors.
    /// @return Pairs of row index and distance, ordered by distance then index.
    /// @throws std::invalid_argument If the row index is invalid or k is not positive.
    virtual std::vector<std::pair<int, double>> knn(Idx query_idx, int k) const = 0;

    /// @brief Finds stored neighbors within an inclusive radius, excluding the query row.
    /// @param query_idx Row position in the dataset.
    /// @param r Distance cutoff; NaN is invalid.
    /// @return Pairs of row index and distance, ordered by distance then index.
    /// @throws std::invalid_argument If the row index is invalid or the radius is NaN.
    virtual std::vector<std::pair<int, double>> radius_query(Idx query_idx, double r) const = 0;

    /// @brief Checks whether the radius contains enough other rows.
    /// @param query_idx Row position in the dataset.
    /// @param r Inclusive distance cutoff; NaN is invalid.
    /// @param at_least Minimum count; nonpositive values need no neighbors.
    /// @return Whether the required count is reached.
    /// @throws std::invalid_argument If the row index is invalid or the radius is NaN.
    virtual bool has_neighbours_within(Idx query_idx, double r, int at_least) const {
        check_radius(r);
        check_query_index(query_idx);
        return at_least <= 0 || static_cast<int>(radius_query(query_idx, r).size()) >= at_least;
    }

    /// @brief Collects neighbor indices without returning distances.
    /// @param query_idx Row position to exclude from its own result.
    /// @param r Inclusive distance cutoff; NaN is invalid.
    /// @param[out] out Replaced with the matching row positions; order may vary by implementation.
    /// @throws std::invalid_argument If the row index is invalid or the radius is NaN.
    virtual void radius_ids(Idx query_idx, double r, std::vector<int>& out) const {
        out.clear();
        for (const auto& nb : radius_query(query_idx, r))
        {
            out.push_back(nb.first);
        }
    }

    /// @brief Gets the distance to the last available stored neighbor up to rank k.
    /// @param query_idx Row position in the dataset.
    /// @param k Positive neighbor rank.
    /// @return Distance to that neighbor, or zero when no neighbor exists.
    /// @throws std::invalid_argument If the row index is invalid or k is not positive.
    virtual double kth_distance(Idx query_idx, int k) const {
        const auto nb = knn(query_idx, k);
        return nb.empty() ? 0.0 : nb.back().second;
    }

    /// @brief Finds neighbors of all stored rows in row order.
    /// @param k Positive maximum number of neighbors per row.
    /// @return One sorted neighbor list per dataset row; each list excludes its query row.
    /// @throws std::invalid_argument If k is not positive.
    std::vector<std::vector<std::pair<int, double>>> knn_batch(int k) const {
        check_k(k);
        const int n = n_rows();
        std::vector<std::vector<std::pair<int, double>>> out(n);
        parallel_for(n, [&](Idx i) {
            out[i] = knn(i, k);
        });
        return out;
    }

    /// @return The number of indexed rows.
    virtual int n_rows() const noexcept = 0;

    /// @return The dataset borrowed by this search.
    virtual const Dataset& dataset() const noexcept = 0;

    /// @brief Finds neighbors of an external query.
    /// @param q External query in the dataset's schema and scale.
    /// @param k Positive maximum number of neighbors.
    /// @return Pairs of row index and distance, ordered by distance then index.
    /// @throws std::invalid_argument If k is not positive or the external query is invalid or
    /// unsupported.
    virtual std::vector<std::pair<int, double>> knn(const RowView& q, int k) const = 0;

    /// @brief Finds neighbors of an external query within an inclusive radius.
    /// @param q External query in the dataset's schema and scale.
    /// @param r Distance cutoff; NaN is invalid.
    /// @return Pairs of row index and distance, ordered by distance then index.
    /// @throws std::invalid_argument If the radius is NaN or the external query is invalid or
    /// unsupported.
    virtual std::vector<std::pair<int, double>> radius_query(const RowView& q, double r) const = 0;

    /// @brief Gets the distance to the last available external neighbor up to rank k.
    /// @param q External query in the dataset's schema and scale.
    /// @param k Positive neighbor rank.
    /// @return Distance to that neighbor, or zero when the index is empty.
    /// @throws std::invalid_argument If k is not positive or the external query is invalid or
    /// unsupported.
    virtual double kth_distance(const RowView& q, int k) const {
        const auto nb = knn(q, k);
        return nb.empty() ? 0.0 : nb.back().second;
    }

    /// @brief Rejects configurations that only support indexed-row queries.
    /// @throws std::invalid_argument If the search only accepts indexed rows.
    virtual void check_external_ready() const {
    }

    /// @brief Returns the kth-neighbor distances of all stored rows in row order.
    /// @param k Positive neighbor rank.
    /// @return One distance per dataset row, using the last available neighbor if fewer than k
    /// exist.
    /// @throws std::invalid_argument If k is not positive.
    std::vector<double> kth_distance_all(int k) const {
        check_k(k);
        const int n = n_rows();
        std::vector<double> out(n);
        parallel_for(n, [&](Idx i) {
            out[i] = kth_distance(i, k);
        });
        return out;
    }

    /// @brief Returns the kth-neighbor distance for each external row.
    /// @param num Scaled numeric coordinates in row-major order.
    /// @param cat Encoded categories in row-major order.
    /// @param m Number of external rows in both blocks.
    /// @param k Positive neighbor rank.
    /// @return One distance per external row, in input order.
    /// @throws std::invalid_argument If the batch is invalid or k is not positive.
    /// @throws std::length_error If a block size overflows.
    std::vector<double> kth_distance_batch(std::span<const double> num,
                                           std::span<const int> cat,
                                           std::size_t m,
                                           int k) const {
        check_k(k);
        return detail::map_query_batch<double>(*this, num, cat, m, [&](const RowView& row) {
            return kth_distance(row, k);
        });
    }

    /// @brief Validates external-query support, block lengths and finite numeric values.
    /// @param num Scaled numeric block with m * n_num entries.
    /// @param cat Encoded categorical block with m * n_cat entries.
    /// @param m Number of external rows.
    /// @throws std::invalid_argument If the batch fails validation.
    /// @throws std::length_error If a block size exceeds size_t.
    void validate_batch(std::span<const double> num,
                        std::span<const int> cat,
                        std::size_t m) const {
        const Dataset& d = dataset();
        const auto num_size = detail::checked_size_product(m, static_cast<std::size_t>(d.n_num()));
        const auto cat_size = detail::checked_size_product(m, static_cast<std::size_t>(d.n_cat()));
        if (num.size() != num_size || cat.size() != cat_size)
        {
            mixdex::detail::fail<std::invalid_argument>(
                "query batch does not match the dataset schema");
        }
        check_external_ready();
        detail::require_finite(num, kNonfiniteQuery);
    }

    /// @brief Finds up to k neighbors for each external row in batch order.
    /// @param num Scaled numeric coordinates in row-major order.
    /// @param cat Encoded categories in row-major order.
    /// @param m Number of external rows in both blocks.
    /// @param k Positive maximum number of neighbors per query.
    /// @return One list of index-distance pairs per query, sorted by distance then index.
    /// @throws std::invalid_argument If the batch is invalid or k is not positive.
    /// @throws std::length_error If a block size overflows.
    std::vector<std::vector<std::pair<int, double>>> knn_query_batch(std::span<const double> num,
                                                                     std::span<const int> cat,
                                                                     std::size_t m,
                                                                     int k) const {
        check_k(k);
        return detail::map_query_batch<std::vector<std::pair<int, double>>>(
            *this, num, cat, m, [&](const RowView& row) {
                return knn(row, k);
            });
    }

    /// @brief Finds neighbors within the inclusive radius for each external row.
    /// @param num Scaled numeric coordinates in row-major order.
    /// @param cat Encoded categories in row-major order.
    /// @param m Number of external rows in both blocks.
    /// @param r Distance cutoff. NaN is invalid.
    /// @return One list of index-distance pairs per query, sorted by distance then index.
    /// @throws std::invalid_argument If the batch is invalid or the radius is NaN.
    /// @throws std::length_error If a block size overflows.
    std::vector<std::vector<std::pair<int, double>>> radius_query_batch(std::span<const double> num,
                                                                        std::span<const int> cat,
                                                                        std::size_t m,
                                                                        double r) const {
        check_radius(r);
        return detail::map_query_batch<std::vector<std::pair<int, double>>>(
            *this, num, cat, m, [&](const RowView& row) {
                return radius_query(row, r);
            });
    }

protected:
    /// @param active Whether the search uses mutual reachability.
    /// @throws std::invalid_argument If an external query has no core distance.
    static void require_composite_query(bool active) {
        if (active)
        {
            mixdex::detail::fail<std::invalid_argument>(
                "external queries are not supported in mreach mode");
        }
    }

    /// @param k Validated neighbor limit.
    /// @return Capacity bounded by the number of indexed rows.
    int heap_capacity(int k) const noexcept {
        return std::min(k, n_rows());
    }

    /// @param row Query position in the borrowed Dataset.
    /// @throws std::invalid_argument If the row is outside the Dataset.
    void check_query_index(Idx row) const {
        detail::checked_row_index(row, dataset().n_rows(), "query row out of range");
    }

    /// @param q External row in the indexed schema.
    /// @param k Positive neighbor limit.
    /// @param active One flag per indexed row.
    /// @param excluded Sorted row indices to skip.
    /// @throws std::invalid_argument If the query or filter is invalid.
    void check_filtered_query(const RowView& q,
                              int k,
                              std::span<const unsigned char> active,
                              std::span<const int> excluded) const;

    /// @param values One finite nonnegative distance per indexed row.
    /// @throws std::invalid_argument If the length or a value is invalid.
    void check_core_distances(std::span<const double> values) const {
        detail::check_core_count(values.size(), static_cast<std::size_t>(n_rows()));
        for (double value : values)
        {
            detail::check_core_value(value);
        }
    }

    /// @param q Query matching the indexed blocks; explicit sets use sorted distinct nonnegative
    /// codes.
    /// @throws std::invalid_argument If the schema, coordinates or explicit sets are invalid.
    void check_row(const RowView& q) const {
        const Dataset& d = dataset();
        if (q.num.size() != static_cast<std::size_t>(d.n_num()) ||
            q.cat.size() != static_cast<std::size_t>(d.n_cat()))
        {
            mixdex::detail::fail<std::invalid_argument>(
                "query row does not match the dataset schema");
        }
        if (!q.cat_sets.empty() && q.cat_sets.size() != q.cat.size())
        {
            mixdex::detail::fail<std::invalid_argument>(
                "query set block does not match categorical columns");
        }
        for (const auto& values : q.cat_sets)
        {
            if (!std::is_sorted(values.begin(), values.end()) ||
                std::adjacent_find(values.begin(), values.end()) != values.end() ||
                (!values.empty() && values.front() < 0))
            {
                mixdex::detail::fail<std::invalid_argument>(
                    "query sets must have sorted distinct nonnegative codes");
            }
        }
        detail::require_finite(q.num, kNonfiniteQuery);
    }

private:
    static constexpr char kNonfiniteQuery[] = "query row contains NaN or inf";
};

/// @brief Accepts core distances for mutual-reachability search.
class MutualReachabilitySearch : public NeighbourSearch {
public:
    /// @brief Sets the core distances for indexed mutual-reachability queries.
    /// @param cd One finite, nonnegative core distance per indexed row.
    /// @throws std::invalid_argument If the count or any core distance is invalid.
    virtual void set_core_dist(const std::vector<double>& cd) = 0;
};

/// @brief Builds a search borrowing a Dataset that outlives it.
/// @param data Dataset that outlives the search.
/// @param method Search implementation.
/// @param leaf_size Positive tree leaf capacity; unused by exhaustive search.
/// @return A search using the composite distance.
/// @throws std::invalid_argument If the method or BallTree leaf size is invalid.
std::unique_ptr<NeighbourSearch> make_search(const Dataset& data,
                                             SearchMethod method,
                                             int leaf_size);

std::unique_ptr<NeighbourSearch> make_search(const Dataset&&, SearchMethod, int) = delete;

/// @brief Builds a mutual-reachability search borrowing a Dataset that outlives it.
/// @param data Dataset that outlives the search.
/// @param method Search implementation.
/// @param leaf_size Positive tree leaf capacity; unused by exhaustive search.
/// @return A search that accepts core distances.
/// @throws std::invalid_argument If the method or BallTree leaf size is invalid.
std::unique_ptr<MutualReachabilitySearch> make_mreach_search(const Dataset& data,
                                                             SearchMethod method,
                                                             int leaf_size);

std::unique_ptr<MutualReachabilitySearch> make_mreach_search(const Dataset&&,
                                                             SearchMethod,
                                                             int) = delete;

}  // namespace mixdex
