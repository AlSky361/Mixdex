/// @file dataset.hpp
/// @brief Declares Dataset storage, validation policies and cleanup reports.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "mixdex/data/feature.hpp"
#include "mixdex/data/row_view.hpp"
#include "mixdex/utils/aliases.hpp"
#include "mixdex/utils/strided_span.hpp"

namespace mixdex {

/// @brief Controls validation of rows and constant features.
enum class DatasetPolicy {
    Strict,
    Clean,
    KeepConstants  ///< Applies strict row checks and keeps constant features.
};

/// Records construction cleanup and projection after weight changes.
struct PreprocessReport {
    std::size_t rows_dropped_missing{0};    ///< NaN, infinity or a negative category code.
    std::size_t rows_dropped_duplicate{0};  ///< Exact duplicates; signed zeros compare equal.
    std::vector<int>
        columns_dropped_constant_idx;  ///< Removed constants in the original feature order.
    std::vector<std::string>
        columns_dropped_constant_name;  ///< Names in the same order as the constant indices.
    std::vector<int> columns_dropped_zero_weight_idx;  ///< Indices at the time of set_weights.
    std::vector<std::string>
        columns_dropped_zero_weight_name;  ///< Names in the same order as the zero-weight indices.

    /// @return Whether cleanup and weight projection removed no rows or features.
    constexpr bool empty() const noexcept {
        return rows_dropped_missing == 0 && rows_dropped_duplicate == 0 &&
               columns_dropped_constant_idx.empty() && columns_dropped_zero_weight_idx.empty();
    }
};

/// @brief Receives cleanup diagnostics during dataset construction.
using PreprocessWarningHandler = std::function<void(const std::string&)>;

/// @brief Sends Clean-policy warnings to stderr.
/// @param msg Warning text to write.
void default_preprocess_warning_handler(const std::string& msg);

/// Own separate row-major blocks; feature metadata lists numeric columns first.
class Dataset {
    using CategorySetDictionaries = std::map<int, std::vector<std::vector<Code>>>;

public:
    Dataset() = default;

    /// @brief Copies the storage and starts an independent index revision sequence.
    Dataset(const Dataset&) = default;

    /// @param other Dataset to move from; its existing indices become stale.
    Dataset(Dataset&& other) noexcept(noexcept(CategorySetDictionaries{}));

    /// @param other Dataset to copy.
    /// @return This dataset; replacing its storage invalidates existing indices.
    Dataset& operator=(const Dataset& other);

    /// @param other Dataset whose storage is exchanged with this dataset.
    /// @return This dataset; an exchange invalidates indices for both datasets.
    Dataset& operator=(Dataset&& other) noexcept;

    /// @brief Constructs a dataset from feature columns.
    /// @param num_features Numeric columns of equal length.
    /// @param cat_features Encoded categorical columns of the same length.
    /// @param feat_names Feature names in numeric-then-categorical order.
    /// @param policy Validation or cleanup policy.
    /// @param on_warning Receives cleanup diagnostics.
    /// @throws std::invalid_argument If the schema, policy or rows violate the construction rules.
    /// @throws std::length_error If the row or feature count exceeds the index range.
    explicit Dataset(
        const std::vector<NumFeature>& num_features,
        const std::vector<CategoricalFeature>& cat_features,
        const std::vector<std::string>& feat_names,
        DatasetPolicy policy = DatasetPolicy::Strict,
        const PreprocessWarningHandler& on_warning = default_preprocess_warning_handler);

    /// @brief Constructs a dataset from separate row-major blocks.
    /// @param num_data Numeric values with n * n_num entries.
    /// @param cat_data Encoded categories with n * n_cat entries.
    /// @param n Row count.
    /// @param n_num Number of numeric features.
    /// @param n_cat Number of categorical features.
    /// @param feat_types Feature types in numeric-then-categorical order.
    /// @param num_types Quantile conventions for the numeric features.
    /// @param feat_names Feature names in feature order.
    /// @param policy Validation or cleanup policy.
    /// @param on_warning Receives cleanup diagnostics.
    /// @throws std::invalid_argument If the blocks, schema, policy or rows violate the construction
    /// rules.
    /// @throws std::length_error If the row or feature count exceeds the index range.
    explicit Dataset(
        std::vector<double> num_data,
        std::vector<Code> cat_data,
        std::size_t n,
        std::size_t n_num,
        std::size_t n_cat,
        std::vector<FeatureType> feat_types,
        std::vector<NumericType> num_types,
        std::vector<std::string> feat_names,
        DatasetPolicy policy = DatasetPolicy::Strict,
        const PreprocessWarningHandler& on_warning = default_preprocess_warning_handler);

    /// @param i Valid dataset row index.
    /// @return Numeric values borrowed until dataset storage changes.
    std::span<const double> row_num_span(Idx i) const noexcept {
        if (n_num_ == 0)
        {
            return {};
        }
        return {num_data_.data() + static_cast<std::size_t>(i) * n_num_, n_num_};
    }

    /// @param i Valid dataset row index.
    /// @return Category codes borrowed until dataset storage changes.
    std::span<const Code> row_cat_span(Idx i) const noexcept {
        if (n_cat_ == 0)
        {
            return {};
        }
        return {cat_data_.data() + static_cast<std::size_t>(i) * n_cat_, n_cat_};
    }

    /// @param i Valid dataset row index.
    /// @return The row in both feature blocks, borrowed until storage changes.
    RowView row(Idx i) const noexcept {
        return {row_num_span(i), row_cat_span(i)};
    }

    /// Borrow a numeric column; the view expires when storage changes.
    /// @param k Zero-based numeric column index.
    /// @return A view with one value per row.
    StridedSpan<double> col_num_span(Idx k) const noexcept {
        return StridedSpan<double>(
            n_ == 0 ? num_data_.data() : num_data_.data() + static_cast<std::size_t>(k),
            static_cast<std::size_t>(n_num()),
            static_cast<std::size_t>(n_rows()));
    }

    /// Borrow a categorical column; the view expires when storage changes.
    /// @param k Zero-based categorical column index.
    /// @return A view with one code per row.
    StridedSpan<Code> col_cat_span(Idx k) const noexcept {
        return StridedSpan<int>(
            n_ == 0 ? cat_data_.data() : cat_data_.data() + static_cast<std::size_t>(k),
            static_cast<std::size_t>(n_cat()),
            static_cast<std::size_t>(n_rows()));
    }

    /// @param k Valid categorical feature index.
    /// @return One past the largest stored code, or zero when no code is stored.
    std::size_t categories_size(Idx k) const noexcept {
        return static_cast<std::size_t>(cat_code_limits_[k]);
    }

    /// @return Number of prepared rows after cleanup or projection.
    constexpr int n_rows() const noexcept {
        return static_cast<int>(n_);
    }

    /// @return Number of retained numeric features.
    constexpr int n_num() const noexcept {
        return static_cast<int>(n_num_);
    }

    /// @return Number of retained categorical features, including set-valued features.
    constexpr int n_cat() const noexcept {
        return static_cast<int>(n_cat_);
    }

    /// @return Total number of retained features across both blocks.
    constexpr int n_cols() const noexcept {
        return static_cast<int>(feat_types_.size());
    }

    /// @return Whether there are zero rows; the schema can still have features.
    constexpr bool empty() const noexcept {
        return n_ == 0;
    }

    /// @param k Valid feature index in numeric-then-categorical order.
    /// @return The feature kind.
    FeatureType feat_type(Idx k) const noexcept;

    /// @param k Valid numeric feature index.
    /// @return The numeric quantile convention.
    NumericType num_type(Idx k) const noexcept;

    /// @param k Valid feature index in numeric-then-categorical order.
    /// @return The feature name, borrowed until dataset storage changes.
    const std::string& feat_name(Idx k) const noexcept;

    /// @brief Rechecks rows and applies the construction rule for constants.
    /// @throws std::invalid_argument If the schema, values, duplicates or constants violate the
    /// policy.
    /// @throws std::length_error If the row or feature count exceeds the index range.
    void validate() const;

    /// @return Whether construction permits constant features.
    bool keeps_constant_columns() const noexcept {
        return keep_constant_columns_;
    }

    /// @return Cleanup and projection results for the current dataset.
    const PreprocessReport& preprocess_report() const noexcept {
        return report_;
    }

    /// @return The borrowed row-major numeric block.
    const std::vector<double>& num_data() const noexcept {
        return num_data_;
    }

    /// @return The borrowed row-major categorical block.
    const std::vector<Code>& cat_data() const noexcept {
        return cat_data_;
    }

    /// Require finite nonnegative weights with a positive finite sum and finite reciprocal.
    /// Zero weights remove features and resulting duplicate rows; keep the first row.
    /// Callers must rebuild existing indices; removed features cannot be restored here.
    /// @param weights One weight per feature in feature order.
    /// @throws std::invalid_argument If the count, weights, sum or reciprocal violate these rules.
    void set_weights(std::vector<double> weights);

    /// Attach a dictionary of distinct finite sets to categorical column k.
    /// Codes index the dictionary; rebuild indices after changing it.
    /// @param k Categorical column index.
    /// @param sets Member codes for each stored set code.
    /// @throws std::invalid_argument If the column or coverage is invalid, members are negative,
    /// or two sets are equal after sorting and deduplication.
    void set_category_sets(Idx k, std::vector<std::vector<Code>> sets);

    /// @return Set dictionaries keyed by categorical feature index.
    const auto& category_sets() const noexcept {
        return cat_set_dictionaries_;
    }

    /// @param k Categorical feature index.
    /// @param a,b Encoded feature values.
    /// @return The mismatch indicator for scalar codes or Jaccard distance for known sets. Unequal
    /// codes with an unknown set have distance one.
    double categorical_distance(Idx k, Code a, Code b) const noexcept;

    /// @param k Categorical feature index.
    /// @param query Sorted distinct member codes.
    /// @param stored Code of a stored set.
    /// @return Jaccard distance to the stored set, or one if the set is unavailable.
    double categorical_distance(Idx k, std::span<const Code> query, Code stored) const noexcept;

    /// @param k Valid feature index in numeric-then-categorical order.
    /// @return The feature weight, defaulting to one.
    double weight(Idx k) const noexcept {
        return weights_.empty() ? 1.0 : weights_[static_cast<std::size_t>(k)];
    }

    /// @return The reciprocal of the explicit weight sum, or zero before weights are set.
    double inv_weights_sum() const noexcept {
        return inv_weight_sum_;
    }

    /// @return Whether explicit weights are stored.
    bool has_weights() const noexcept {
        return !weights_.empty();
    }

private:
    friend class DatasetRevision;

    struct Revision {
        Revision() = default;

        // A copy starts its own revision sequence.
        Revision(const Revision&) noexcept : value(0) {
        }

        Revision& operator=(const Revision&) = delete;

        std::uint64_t value{0};
    };

    void advance_revision() noexcept;

    void swap_storage(Dataset& other) noexcept;
    void finish_construction(DatasetPolicy policy, const PreprocessWarningHandler& on_warning);

    void check_limits() const;
    void check_structure() const;

    // Check the schema, then missing values, duplicates and constant columns.
    void validate_all(std::vector<Code>* cat_max,
                      DatasetPolicy policy,
                      const PreprocessWarningHandler& on_warning);

    // Strict rejects invalid values. Clean marks rows containing them.
    void scan_values(std::vector<Code>* cat_max,
                     DatasetPolicy policy,
                     std::vector<unsigned char>* rows_missing) const;

    // Compare finite coordinates exactly. Clean keeps the first surviving row.
    void check_duplicates(DatasetPolicy policy,
                          const std::vector<unsigned char>& rows_dropped_already,
                          std::vector<unsigned char>* rows_duplicate) const;

    void drop_rows(const std::vector<unsigned char>& rows_missing,
                   const std::vector<unsigned char>& rows_duplicate);

    // Zero-row datasets have no constant columns.
    std::vector<unsigned char> find_constant_columns() const;
    void check_constant_columns() const;
    void drop_constant_columns();
    void project_columns(std::span<const unsigned char> keep);

    // Separate row-major blocks. Set-valued features store dictionary codes in cat_data_.
    std::vector<double> num_data_;
    std::vector<Code> cat_data_;

    // One past the largest code in each categorical column, or zero for an empty column.
    std::vector<int> cat_code_limits_;

    // Shared feature metadata lists numeric columns first.
    std::vector<FeatureType> feat_types_;
    std::vector<NumericType> num_types_;
    std::vector<std::string> feat_names_;

    std::size_t n_{0};
    std::size_t n_num_{0};
    std::size_t n_cat_{0};

    CategorySetDictionaries cat_set_dictionaries_;

    std::vector<double> weights_;
    double inv_weight_sum_{0.0};

    bool keep_constant_columns_{false};
    PreprocessReport report_;
    Revision revision_;
};

}  // namespace mixdex
