/// @file record_schema.cpp

#include "mixdex/record_schema.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "mixdex/utils/checked_arithmetic.hpp"
#include "mixdex/utils/exceptions.hpp"
#include "record_coordinates.hpp"

namespace mixdex {
namespace {

const RecordValue& get_value(const NamedRecord& row, const std::string& name) {
    const auto found = row.find(name);
    if (found == row.end() || std::holds_alternative<std::monostate>(found->second))
    {
        mixdex::detail::fail<std::invalid_argument>("missing record field: " + name);
    }
    return found->second;
}

template <class T>
const T& typed_value(const RecordValue& value, const std::string& name) {
    const auto* typed = std::get_if<T>(&value);
    if (typed == nullptr)
    {
        mixdex::detail::fail<std::invalid_argument>("invalid record field type: " + name);
    }
    return *typed;
}

double numeric_value(const RecordValue& value, const std::string& name) {
    const auto* number = std::get_if<double>(&value);
    const double result =
        number != nullptr ? *number : static_cast<double>(typed_value<std::int64_t>(value, name));
    if (!std::isfinite(result))
    {
        mixdex::detail::fail<std::invalid_argument>("nonfinite numeric record field: " + name);
    }
    return result;
}

std::int64_t cyclic_position(const RecordValue& value,
                             std::int64_t period,
                             const std::string& name) {
    const auto position = typed_value<std::int64_t>(value, name);
    if (position < 0 || position >= period)
    {
        mixdex::detail::fail<std::invalid_argument>("cyclic record field is outside its period: " +
                                                    name);
    }
    return position;
}

std::size_t ordinal_rank(const RecordValue& value,
                         const std::vector<RecordLabel>& levels,
                         const std::string& name) {
    const auto found = std::find_if(levels.begin(), levels.end(), [&](const RecordLabel& level) {
        return std::visit(
            [&](const auto& label) {
                const auto* observed = std::get_if<std::decay_t<decltype(label)>>(&value);
                return observed != nullptr && label == *observed;
            },
            level);
    });
    if (found == levels.end())
    {
        mixdex::detail::fail<std::invalid_argument>("unknown ordinal value: " + name);
    }
    return static_cast<std::size_t>(found - levels.begin());
}

double weight_sum(std::span<const double> weights) {
    const double total = std::accumulate(weights.begin(), weights.end(), 0.0);
    if (!std::isfinite(total) || total <= 0.0 || !std::isfinite(1.0 / total))
    {
        mixdex::detail::fail<std::invalid_argument>(
            "record weights require a positive finite sum and reciprocal");
    }
    return total;
}

void validate_schema(std::span<const RecordField> schema) {
    std::set<std::string> names;
    std::vector<double> weights;
    weights.reserve(schema.size());
    for (const auto& field : schema)
    {
        if (field.name.empty() || !names.insert(field.name).second)
        {
            mixdex::detail::fail<std::invalid_argument>(
                "record field names must be nonempty and unique");
        }
        if (!std::isfinite(field.weight) || field.weight < 0.0)
        {
            mixdex::detail::fail<std::invalid_argument>(
                "record field weights must be finite and nonnegative");
        }
        weights.push_back(field.weight);
    }
    weight_sum(weights);
}

std::string coordinate_name(const std::string& name, std::size_t part) {
    return name + "[" + std::to_string(part) + "]";
}

template <class T>
std::vector<T> row_major(const std::vector<std::vector<T>>& cols, std::size_t rows) {
    std::vector<T> buffer;
    buffer.reserve(detail::checked_size_product(rows, cols.size()));
    for (std::size_t i = 0; i < rows; ++i)
    {
        for (const auto& column : cols)
        {
            buffer.push_back(column[i]);
        }
    }
    return buffer;
}

}  // namespace

struct PreparedRecords::Builder {
    explicit Builder(std::span<const NamedRecord> input) : rows_(input) {
    }

    template <class T, class F>
    std::vector<T> read_column(const std::string& name, F read) const {
        std::vector<T> col;
        col.reserve(rows_.size());
        for (const auto& row : rows_)
        {
            col.push_back(read(get_value(row, name), name));
        }
        return col;
    }

    void check_width(std::size_t width) const {
        detail::checked_index_size(width);
        const auto limit = static_cast<std::size_t>(std::numeric_limits<Idx>::max());
        if (width > limit - (numeric_.size() + categorical_.size()))
        {
            mixdex::detail::fail<std::length_error>("record schema exceeds the feature limit");
        }
        detail::checked_size_product(rows_.size(), width);
    }

    void add(const RecordField& field, const RecordNumeric& spec) {
        if (spec.type != NumericType::Continuous && spec.type != NumericType::Discrete)
        {
            mixdex::detail::fail<std::invalid_argument>("invalid numeric record field type: " +
                                                        field.name);
        }
        auto values = read_column<double>(field.name, numeric_value);
        if (std::ranges::all_of(values, [&](double val) {
                return val == values.front();
            }))
        {
            return;
        }
        check_width(1);
        result_.numeric_fields_.push_back(field.name);
        numeric_types_.push_back(spec.type);
        numeric_weights_.push_back(field.weight);
        numeric_.push_back(std::move(values));
    }

    void add(const RecordField& field, const RecordCategory&) {
        const auto values = read_column<std::string>(field.name, typed_value<std::string>);
        auto encoder = LabelEncoder::fit(values);
        if (encoder.classes().size() == 1)
        {
            return;
        }
        check_width(1);
        add_categories(field.name, 0, field.weight, encoder.transform(values));
        result_.categorical_blocks_.emplace_back(ScalarBlock{field.name, std::move(encoder)});
    }

    void add(const RecordField& field, const RecordCategorySet&) {
        using Labels = std::vector<std::string>;
        const auto values = read_column<Labels>(field.name, typed_value<Labels>);
        auto encoder = SetEncoder::fit(values);
        if (encoder.classes().size() == 1)
        {
            return;
        }
        check_width(1);
        const auto column = categorical_.size();
        add_categories(field.name, 0, field.weight, encoder.transform(values));
        result_.categorical_blocks_.emplace_back(SetBlock{field.name, std::move(encoder), column});
        result_.has_sets_ = true;
    }

    void add(const RecordField& field, const RecordCyclic& spec) {
        if (spec.period < 2 || spec.period % 2 != 0)
        {
            mixdex::detail::fail<std::invalid_argument>(
                "cyclic record period must be even and at least two");
        }
        const auto half = spec.period / 2;
        if (!std::in_range<Idx>(half))
        {
            mixdex::detail::fail<std::length_error>(
                "cyclic record field exceeds the feature limit");
        }
        const auto width = static_cast<std::size_t>(half);
        check_width(width);
        const double weight = field.weight / static_cast<double>(half);
        require_positive_coordinate(weight);
        const auto positions =
            read_column<std::int64_t>(field.name, [&](const auto& value, const auto& name) {
                return cyclic_position(value, spec.period, name);
            });
        for (std::size_t part = 0; part < width; ++part)
        {
            std::vector<Code> codes;
            codes.reserve(rows_.size());
            for (const auto pos : positions)
            {
                codes.push_back(detail::cyclic_bit(pos, static_cast<std::int64_t>(part), half));
            }
            add_categories(field.name, part, weight, std::move(codes));
        }
        result_.categorical_blocks_.emplace_back(CyclicBlock{field.name, spec.period});
    }

    void add(const RecordField& field, const RecordOrdinal& spec) {
        if (spec.levels.size() < 2 ||
            std::set<RecordLabel>(spec.levels.begin(), spec.levels.end()).size() !=
                spec.levels.size())
        {
            mixdex::detail::fail<std::invalid_argument>(
                "ordinal record field requires distinct ordered levels");
        }
        const auto width = spec.levels.size() - 1;
        check_width(width);
        auto gaps = spec.gaps.empty() ? std::vector<double>(width, 1.0) : spec.gaps;
        if (gaps.size() != width || std::ranges::any_of(gaps, [](double gap) {
                return !std::isfinite(gap) || gap <= 0.0;
            }))
        {
            mixdex::detail::fail<std::invalid_argument>(
                "ordinal record field requires one positive finite gap per step");
        }
        const double total = weight_sum(gaps);
        const auto ranks =
            read_column<std::size_t>(field.name, [&](const auto& value, const auto& name) {
                return ordinal_rank(value, spec.levels, name);
            });
        for (std::size_t part = 0; part < width; ++part)
        {
            const double weight = field.weight * (gaps[part] / total);
            require_positive_coordinate(weight);
            std::vector<Code> codes;
            codes.reserve(rows_.size());
            for (const auto rank : ranks)
            {
                codes.push_back(detail::ordinal_bit(rank, part));
            }
            add_categories(field.name, part, weight, std::move(codes));
        }
        result_.categorical_blocks_.emplace_back(OrdinalBlock{field.name, spec.levels});
    }

    PreparedRecords finish() {
        const auto n_num = numeric_.size();
        const auto n_cat = categorical_.size();
        std::vector<FeatureType> types(n_num, FeatureType::Numeric);
        types.insert(types.end(), n_cat, FeatureType::Categorical);

        std::vector<std::string> names;
        names.reserve(n_num + n_cat);
        for (const auto& field : result_.numeric_fields_)
        {
            names.push_back(coordinate_name(field, 0));
        }
        names.insert(names.end(), categorical_names_.begin(), categorical_names_.end());
        Dataset raw(row_major(numeric_, rows_.size()),
                    row_major(categorical_, rows_.size()),
                    rows_.size(),
                    n_num,
                    n_cat,
                    std::move(types),
                    std::move(numeric_types_),
                    std::move(names),
                    DatasetPolicy::KeepConstants);
        if (n_num == 0)
        {
            result_.dataset_ = std::move(raw);
        }
        else
        {
            result_.scaler_ = Scaler::fit(raw);
            result_.dataset_ = result_.scaler_.transform(raw);
        }
        numeric_weights_.insert(
            numeric_weights_.end(), categorical_weights_.begin(), categorical_weights_.end());
        if (!numeric_weights_.empty())
        {
            result_.dataset_.set_weights(std::move(numeric_weights_));
        }
        for (const auto& block : result_.categorical_blocks_)
        {
            if (const auto* sets = std::get_if<SetBlock>(&block))
            {
                result_.dataset_.set_category_sets(static_cast<Idx>(sets->column),
                                                   sets->encoder.dictionary());
            }
        }
        return std::move(result_);
    }

private:
    static void require_positive_coordinate(double weight) {
        if (weight <= 0.0)
        {
            mixdex::detail::fail<std::invalid_argument>(
                "positive record weight underflows during expansion");
        }
    }

    void add_categories(const std::string& name,
                        std::size_t part,
                        double weight,
                        std::vector<Code> codes) {
        categorical_.push_back(std::move(codes));
        categorical_names_.push_back(coordinate_name(name, part));
        categorical_weights_.push_back(weight);
    }

    std::span<const NamedRecord> rows_;
    PreparedRecords result_;
    std::vector<std::vector<double>> numeric_;
    std::vector<std::vector<Code>> categorical_;
    std::vector<NumericType> numeric_types_;
    std::vector<std::string> categorical_names_;
    std::vector<double> numeric_weights_;
    std::vector<double> categorical_weights_;
};

PreparedRecords PreparedRecords::fit(std::span<const RecordField> schema,
                                     std::span<const NamedRecord> rows) {
    if (rows.empty())
    {
        mixdex::detail::fail<std::invalid_argument>("record preparation requires at least one row");
    }
    detail::checked_index_size(rows.size());
    validate_schema(schema);
    Builder builder(rows);
    for (const auto& field : schema)
    {
        if (field.weight > 0.0)
        {
            std::visit(
                [&](const auto& spec) {
                    builder.add(field, spec);
                },
                field.feature);
        }
    }
    return builder.finish();
}

PreparedRecordQuery PreparedRecords::prepare_query(const NamedRecord& row) const {
    PreparedRecordQuery query;
    std::vector<double> values;
    values.reserve(numeric_fields_.size());
    for (const auto& name : numeric_fields_)
    {
        values.push_back(numeric_value(get_value(row, name), name));
    }
    if (!values.empty())
    {
        query.numeric_ = scaler_.transform_rows(values, 1);
    }
    query.categorical_.reserve(static_cast<std::size_t>(dataset_.n_cat()));
    if (has_sets_)
    {
        query.sets_.resize(static_cast<std::size_t>(dataset_.n_cat()));
    }
    bool needs_members = false;
    const auto append_block = [&](const auto& fitted) {
        using Block = std::decay_t<decltype(fitted)>;
        const auto& value = get_value(row, fitted.name);
        if constexpr (std::is_same_v<Block, ScalarBlock>)
        {
            const auto& label = typed_value<std::string>(value, fitted.name);
            query.categorical_.push_back(fitted.encoder.encode_query(label));
        }
        else if constexpr (std::is_same_v<Block, SetBlock>)
        {
            using Labels = std::vector<std::string>;
            const auto& labels = typed_value<Labels>(value, fitted.name);
            auto encoded = fitted.encoder.encode_query(labels);
            needs_members = needs_members || static_cast<std::size_t>(encoded.code) ==
                                                 fitted.encoder.dictionary().size();
            query.categorical_.push_back(encoded.code);
            query.sets_[fitted.column] = std::move(encoded.members);
        }
        else if constexpr (std::is_same_v<Block, CyclicBlock>)
        {
            const auto pos = cyclic_position(value, fitted.period, fitted.name);
            const auto half = fitted.period / 2;
            for (std::int64_t cut = 0; cut < half; ++cut)
            {
                query.categorical_.push_back(detail::cyclic_bit(pos, cut, half));
            }
        }
        else if constexpr (std::is_same_v<Block, OrdinalBlock>)
        {
            const auto rank = ordinal_rank(value, fitted.levels, fitted.name);
            for (std::size_t part = 0; part < fitted.levels.size() - 1; ++part)
            {
                query.categorical_.push_back(detail::ordinal_bit(rank, part));
            }
        }
    };
    for (const auto& block : categorical_blocks_)
    {
        std::visit(append_block, block);
    }
    if (!needs_members)
    {
        query.sets_.clear();
    }
    return query;
}

}  // namespace mixdex
