/// @file types.cpp

#include <iostream>
#include <stdexcept>
#include <utility>

#include "data/revision.hpp"
#include "mixdex/data/dataset.hpp"
#include "mixdex/data/dataset_revision.hpp"
#include "mixdex/utils/aliases.hpp"
#include "mixdex/utils/checked_arithmetic.hpp"
#include "mixdex/utils/exceptions.hpp"

namespace mixdex {

void default_preprocess_warning_handler(const std::string& msg) {
    std::cerr << "mixdex: " << msg << '\n';
}

Dataset::Dataset(Dataset&& other) noexcept(noexcept(CategorySetDictionaries{})) {
    swap_storage(other);
    other.advance_revision();
}

Dataset& Dataset::operator=(const Dataset& other) {
    if (this != &other)
    {
        Dataset replacement(other);
        swap_storage(replacement);
        advance_revision();
    }
    return *this;
}

Dataset& Dataset::operator=(Dataset&& other) noexcept {
    if (this != &other)
    {
        swap_storage(other);
        advance_revision();
        other.advance_revision();
    }
    return *this;
}

void Dataset::advance_revision() noexcept {
    detail::advance_dataset_revision(revision_.value);
}

DatasetRevision::DatasetRevision(const Dataset& data) :
    data_(&data), value_(detail::capture_dataset_revision(data.revision_.value)) {
}

void DatasetRevision::require_current(const char* message) const {
    if (data_->revision_.value != value_)
    {
        mixdex::detail::fail<std::logic_error>(message);
    }
}

void Dataset::swap_storage(Dataset& other) noexcept {
    using std::swap;
    swap(num_data_, other.num_data_);
    swap(cat_data_, other.cat_data_);
    swap(cat_code_limits_, other.cat_code_limits_);
    swap(feat_types_, other.feat_types_);
    swap(num_types_, other.num_types_);
    swap(feat_names_, other.feat_names_);
    swap(n_, other.n_);
    swap(n_num_, other.n_num_);
    swap(n_cat_, other.n_cat_);
    swap(cat_set_dictionaries_, other.cat_set_dictionaries_);
    swap(weights_, other.weights_);
    swap(inv_weight_sum_, other.inv_weight_sum_);
    swap(keep_constant_columns_, other.keep_constant_columns_);
    swap(report_, other.report_);
}

Dataset::Dataset(const std::vector<NumFeature>& num_features,
                 const std::vector<CategoricalFeature>& cat_features,
                 const std::vector<std::string>& feat_names,
                 DatasetPolicy policy,
                 const PreprocessWarningHandler& on_warning) {
    n_num_ = num_features.size();
    n_cat_ = cat_features.size();

    if (n_num_ > 0)
    {
        n_ = num_features[0].size();
    }
    else if (n_cat_ > 0)
    {
        n_ = cat_features[0].size();
    }
    else
    {
        n_ = 0;
    }

    check_limits();

    if (feat_names.size() != n_num_ + n_cat_)
    {
        mixdex::detail::fail<std::invalid_argument>("Dataset: feature name count mismatch");
    }

    if (n_num_ > 0 && n_cat_ > 0 && num_features[0].size() != cat_features[0].size())
    {
        mixdex::detail::fail<std::invalid_argument>(
            "Dataset: numeric and categorical features have different row counts");
    }

    feat_types_.reserve(n_num_ + n_cat_);
    num_types_.reserve(n_num_);
    feat_names_.reserve(n_num_ + n_cat_);

    num_data_.assign(detail::checked_size_product(n_, n_num_), 0.0);
    for (std::size_t k = 0; k < n_num_; ++k)
    {
        const auto& f = num_features[k];

        if (f.size() != n_)
        {
            mixdex::detail::fail<std::invalid_argument>(
                "Dataset: numeric feature row count mismatch");
        }

        feat_types_.push_back(FeatureType::Numeric);
        num_types_.push_back(f.type);
        feat_names_.push_back(feat_names[k]);

        for (std::size_t i = 0; i < n_; ++i)
        {
            num_data_[i * n_num_ + k] = f.array[i];
        }
    }

    cat_data_.assign(detail::checked_size_product(n_, n_cat_), 0);
    for (std::size_t k = 0; k < n_cat_; ++k)
    {
        const auto& f = cat_features[k];

        if (f.size() != n_)
        {
            mixdex::detail::fail<std::invalid_argument>(
                "Dataset: categorical feature row count mismatch");
        }

        feat_types_.push_back(FeatureType::Categorical);
        feat_names_.push_back(feat_names[n_num_ + k]);

        for (std::size_t i = 0; i < n_; ++i)
        {
            cat_data_[i * n_cat_ + k] = f.encoded[i];
        }
    }

    finish_construction(policy, on_warning);
}

Dataset::Dataset(std::vector<double> num_data,
                 std::vector<Code> cat_data,
                 std::size_t n,
                 std::size_t n_num,
                 std::size_t n_cat,
                 std::vector<FeatureType> feat_types,
                 std::vector<NumericType> num_types,
                 std::vector<std::string> feat_names,
                 DatasetPolicy policy,
                 const PreprocessWarningHandler& on_warning) :
    num_data_(std::move(num_data)),
    cat_data_(std::move(cat_data)),
    feat_types_(std::move(feat_types)),
    num_types_(std::move(num_types)),
    feat_names_(std::move(feat_names)),
    n_(n),
    n_num_(n_num),
    n_cat_(n_cat) {
    finish_construction(policy, on_warning);
}

FeatureType Dataset::feat_type(Idx k) const noexcept {
    return feat_types_[k];
}

NumericType Dataset::num_type(Idx k) const noexcept {
    return num_types_[k];
}

const std::string& Dataset::feat_name(Idx k) const noexcept {
    return feat_names_[k];
}

void Dataset::finish_construction(DatasetPolicy policy,
                                  const PreprocessWarningHandler& on_warning) {
    keep_constant_columns_ = policy == DatasetPolicy::KeepConstants;
    std::vector<Code> mx;
    validate_all(&mx, policy, on_warning);
    cat_code_limits_.resize(mx.size());
    for (std::size_t k = 0; k < mx.size(); ++k)
    {
        cat_code_limits_[k] = mx[k] + 1;
    }
}

}  // namespace mixdex
