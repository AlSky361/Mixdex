/// @file dataset_validation.cpp

#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>

#include "mixdex/data/dataset.hpp"
#include "mixdex/utils/exceptions.hpp"

namespace mixdex {
namespace {

constexpr Code kNoCategoryCode = -1;

void check_size(std::size_t actual, std::size_t expected, const char* message) {
    if (actual != expected)
    {
        mixdex::detail::fail<std::invalid_argument>(message);
    }
}

struct MissingValues {
    std::size_t count = 0;
    std::size_t first_row = 0;
    std::size_t first_column = 0;

    void record(std::size_t row, std::size_t column) noexcept {
        if (count++ == 0)
        {
            first_row = row;
            first_column = column;
        }
    }
};

bool scan_numeric_row(std::span<const double> values, std::size_t row, MissingValues& missing) {
    const auto previous_count = missing.count;
    for (std::size_t k = 0; k < values.size(); ++k)
    {
        if (!std::isfinite(values[k]))
        {
            missing.record(row, k);
        }
    }
    return missing.count != previous_count;
}

bool scan_categorical_row(std::span<const Code> values,
                          std::size_t row,
                          MissingValues& missing,
                          std::vector<Code>* maxima) {
    const auto previous_count = missing.count;
    for (std::size_t k = 0; k < values.size(); ++k)
    {
        const Code code = values[k];
        if (code == std::numeric_limits<Code>::max())
        {
            mixdex::detail::fail<std::invalid_argument>(
                "Dataset: category code leaves no room for max_code + 1");
        }
        if (code < 0)
        {
            missing.record(row, k);
            continue;
        }
        if (maxima && code > (*maxima)[k])
        {
            (*maxima)[k] = code;
        }
    }
    return missing.count != previous_count;
}

void emit_cleanup_warnings(const PreprocessReport& report,
                           const PreprocessWarningHandler& on_warning) {
    if (!report.empty() && on_warning)
    {
        if (report.rows_dropped_missing > 0)
        {
            on_warning("rows dropped for missing values: " +
                       std::to_string(report.rows_dropped_missing));
        }
        if (report.rows_dropped_duplicate > 0)
        {
            on_warning("duplicate rows dropped: " + std::to_string(report.rows_dropped_duplicate));
        }
        for (std::size_t j = 0; j < report.columns_dropped_constant_idx.size(); ++j)
        {
            on_warning("dropped constant feature '" + report.columns_dropped_constant_name[j] +
                       "' (original index " +
                       std::to_string(report.columns_dropped_constant_idx[j]) + ")");
        }
    }
}

}  // namespace

void Dataset::check_limits() const {
    constexpr std::size_t kMax = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (n_ > kMax)
    {
        mixdex::detail::fail<std::length_error>("Dataset: row count exceeds INT_MAX");
    }
    if (n_num_ > kMax || n_cat_ > kMax || n_num_ + n_cat_ > kMax)
    {
        mixdex::detail::fail<std::length_error>("Dataset: feature count exceeds INT_MAX");
    }
}

void Dataset::check_structure() const {
    check_size(feat_types_.size(), n_num_ + n_cat_, "Dataset: feature metadata size mismatch");
    check_size(feat_names_.size(), feat_types_.size(), "Dataset: feature metadata size mismatch");

    if (num_data_.size() != n_ * n_num_)
    {
        mixdex::detail::fail<std::invalid_argument>("Dataset: num_data size mismatch");
    }

    if (cat_data_.size() != n_ * n_cat_)
    {
        mixdex::detail::fail<std::invalid_argument>("Dataset: cat_data size mismatch");
    }

    if (num_types_.size() != n_num_)
    {
        mixdex::detail::fail<std::invalid_argument>("Dataset: num_types size mismatch");
    }

    for (std::size_t k = 0; k < feat_types_.size(); ++k)
    {
        const auto type = feat_types_[k];
        if (k < n_num_)
        {
            if (type != FeatureType::Numeric)
            {
                mixdex::detail::fail<std::invalid_argument>(
                    "numeric features must precede categorical features");
            }
        }
        else if (type != FeatureType::Categorical && type != FeatureType::CategoricalSet)
        {
            mixdex::detail::fail<std::invalid_argument>("invalid categorical feature type");
        }
        else if (type == FeatureType::CategoricalSet &&
                 !cat_set_dictionaries_.contains(static_cast<int>(k - n_num_)))
        {
            mixdex::detail::fail<std::invalid_argument>(
                "attach set dictionaries with set_category_sets");
        }
    }
    for (const auto type : num_types_)
    {
        if (type != NumericType::Continuous && type != NumericType::Discrete)
        {
            mixdex::detail::fail<std::invalid_argument>("invalid numeric feature type");
        }
    }
}

void Dataset::scan_values(std::vector<Code>* cat_max,
                          DatasetPolicy policy,
                          std::vector<unsigned char>* rows_missing) const {
    if (cat_max)
    {
        cat_max->assign(n_cat_, kNoCategoryCode);
    }
    if (rows_missing)
    {
        rows_missing->assign(n_, 0);
    }

    MissingValues numeric, categorical;
    for (std::size_t i = 0; i < n_; ++i)
    {
        const RowView point = row(static_cast<Idx>(i));
        const bool bad_numeric = scan_numeric_row(point.num, i, numeric);
        const bool bad_categorical = scan_categorical_row(point.cat, i, categorical, cat_max);
        if ((bad_numeric || bad_categorical) && rows_missing)
        {
            (*rows_missing)[i] = 1;
        }
    }

    if (numeric.count == 0 && categorical.count == 0)
    {
        return;
    }
    if (policy == DatasetPolicy::Strict)
    {
        std::string msg = "Dataset:";
        if (numeric.count > 0)
        {
            msg += " NaN or inf in numeric values: count=" + std::to_string(numeric.count) +
                   ", first at row " + std::to_string(numeric.first_row) + ", numeric feature " +
                   std::to_string(numeric.first_column) + ";";
        }
        if (categorical.count > 0)
        {
            msg += " negative category codes: count=" + std::to_string(categorical.count) +
                   ", first at row " + std::to_string(categorical.first_row) +
                   ", categorical feature " + std::to_string(categorical.first_column) + ";";
        }
        mixdex::detail::fail<std::invalid_argument>(msg);
    }
}

void Dataset::validate_all(std::vector<Code>* cat_max,
                           DatasetPolicy policy,
                           const PreprocessWarningHandler& on_warning) {
    if (policy != DatasetPolicy::Strict && policy != DatasetPolicy::Clean &&
        policy != DatasetPolicy::KeepConstants)
    {
        mixdex::detail::fail<std::invalid_argument>("invalid DatasetPolicy");
    }

    check_limits();
    check_structure();

    if (policy != DatasetPolicy::Clean)
    {
        scan_values(cat_max, DatasetPolicy::Strict, nullptr);
        check_duplicates(DatasetPolicy::Strict, {}, nullptr);
        if (!keep_constant_columns_)
        {
            check_constant_columns();
        }
        return;
    }

    // Remove rows before checking remaining columns for constancy.
    std::vector<unsigned char> rows_missing, rows_duplicate;
    scan_values(nullptr, policy, &rows_missing);
    check_duplicates(policy, rows_missing, &rows_duplicate);
    drop_rows(rows_missing, rows_duplicate);
    drop_constant_columns();

    emit_cleanup_warnings(report_, on_warning);

    // Removed rows/columns invalidate previous category maxima.
    if (cat_max)
    {
        scan_values(cat_max, DatasetPolicy::Clean, nullptr);
    }
}

void Dataset::validate() const {
    check_limits();
    check_structure();
    scan_values(nullptr, DatasetPolicy::Strict, nullptr);
    check_duplicates(DatasetPolicy::Strict, {}, nullptr);

    if (!keep_constant_columns_)
    {
        check_constant_columns();
    }
    check_size(cat_code_limits_.size(), n_cat_, "Dataset: category count metadata size mismatch");
}

}  // namespace mixdex
