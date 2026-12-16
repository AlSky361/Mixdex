/// @file record_schema.hpp
/// @brief Prepares named records for the mixed-data dataset and search API.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include "mixdex/data/dataset.hpp"
#include "mixdex/encoding.hpp"
#include "mixdex/scale.hpp"
#include "mixdex/utils/constants.hpp"

namespace mixdex {

/// @brief Fits the numeric scale using the specified quantile convention.
struct RecordNumeric {
    NumericType type{NumericType::Continuous};  ///< Quantile convention used during fitting.
};

/// @brief Compares scalar labels by equality.
struct RecordCategory {};

/// @brief Compares sets of string labels using Jaccard distance.
struct RecordCategorySet {};

/// @brief Compares integer positions by normalized shortest-arc distance.
struct RecordCyclic {
    std::int64_t period{24};  ///< Positive even period of at least two.
};

/// @brief Represents an ordinal level as an integer or a string.
using RecordLabel = std::variant<std::int64_t, std::string>;

/// @brief Compares levels by normalized distance along an ordered scale.
struct RecordOrdinal {
    std::vector<RecordLabel> levels;  ///< Distinct levels, from lowest to highest.
    std::vector<double> gaps;         ///< Positive adjacent steps, or empty for equal steps.
};

/// @brief Selects how a named field is prepared.
using RecordFeature =
    std::variant<RecordNumeric, RecordCategory, RecordCategorySet, RecordCyclic, RecordOrdinal>;

/// @brief Describes the transformation and weight of a named input field.
struct RecordField {
    std::string name;                                     ///< Key used in source records.
    RecordFeature feature;                                ///< Preparation rule.
    double weight{constants::kDefaultRecordFieldWeight};  ///< Weight before coordinate expansion.
};

/// @brief Stores a raw record value, with monostate representing a missing value.
using RecordValue =
    std::variant<std::monostate, double, std::int64_t, std::string, std::vector<std::string>>;

/// @brief Stores raw values keyed by their names.
using NamedRecord = std::unordered_map<std::string, RecordValue>;

/// @brief Owns the transformed coordinates of an external search query.
class PreparedRecordQuery {
public:
    /// @return Borrowed coordinates valid while this query owns them.
    RowView view() const& noexcept {
        return {numeric_, categorical_, sets_};
    }

    RowView view() const&& = delete;

private:
    friend class PreparedRecords;

    std::vector<double> numeric_;
    std::vector<Code> categorical_;
    std::vector<std::vector<Code>> sets_;
};

/// @brief Owns a prepared dataset and the fitted transforms for external records.
class PreparedRecords {
public:
    /// @brief Copies the dataset and its fitted query transforms.
    PreparedRecords(const PreparedRecords&) = default;

    /// @brief Transfers the dataset and its fitted query transforms.
    PreparedRecords(PreparedRecords&&) = default;

    PreparedRecords& operator=(const PreparedRecords&) = delete;
    PreparedRecords& operator=(PreparedRecords&&) = delete;

    /// @param schema Ordered field specs with unique nonempty names.
    /// @param rows Nonempty records with valid values for positive-weight fields.
    /// @return Scaled data and its fitted query transforms.
    /// @throws std::invalid_argument If the schema, active values, or prepared rows are invalid.
    /// @throws std::overflow_error If a scaled value cannot be represented.
    /// @throws std::length_error If the schema or the dataset exceeds dimensional limits.
    static PreparedRecords fit(std::span<const RecordField> schema,
                               std::span<const NamedRecord> rows);

    /// @return Borrowed dataset. Keep this object at a stable address while using its index.
    const Dataset& dataset() const& noexcept {
        return dataset_;
    }

    const Dataset& dataset() const&& = delete;

    /// @param row Raw values for the retained fields.
    /// @return An owning query in the fitted dataset's coordinate order.
    /// @throws std::invalid_argument If a retained field is missing or invalid.
    /// @throws std::overflow_error If a scaled value cannot be represented.
    PreparedRecordQuery prepare_query(const NamedRecord& row) const;

private:
    struct Builder;

    struct ScalarBlock {
        std::string name;
        LabelEncoder encoder;
    };

    struct SetBlock {
        std::string name;
        SetEncoder encoder;
        std::size_t column;
    };

    struct CyclicBlock {
        std::string name;
        std::int64_t period;
    };

    struct OrdinalBlock {
        std::string name;
        std::vector<RecordLabel> levels;
    };

    using CategoricalBlock = std::variant<ScalarBlock, SetBlock, CyclicBlock, OrdinalBlock>;

    PreparedRecords() = default;

    Dataset dataset_;
    Scaler scaler_;
    std::vector<std::string> numeric_fields_;
    std::vector<CategoricalBlock> categorical_blocks_;
    bool has_sets_{false};
};

}  // namespace mixdex
