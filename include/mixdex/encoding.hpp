/// @file encoding.hpp
/// @brief Declares fitted label and set encoders.

#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "mixdex/utils/aliases.hpp"

namespace mixdex {

/// Sort and deduplicate labels; sorted inputs need only a linear pass.
/// @param labels Member labels in any order.
/// @return Sorted distinct labels.
std::vector<std::string> canonicalize_category_set(std::vector<std::string> labels);

/// Fitted scalar labels; query encoding never changes the dictionary.
class LabelEncoder {
public:
    /// @brief Fits deterministic codes from the training labels.
    /// @param labels Training labels.
    /// @return An encoder assigning codes in sorted label order.
    /// @throws std::length_error If the label count after deduplication exceeds the code range.
    static LabelEncoder fit(std::vector<std::string> labels);

    /// @brief Gets a stored label code.
    /// @param label Known label value.
    /// @return Its fitted code.
    /// @throws std::invalid_argument If the label was absent during fitting.
    Code encode(const std::string& label) const;

    /// @param labels Fitted labels to encode.
    /// @return Fitted codes in input order.
    /// @throws std::invalid_argument If a label was absent during fitting.
    std::vector<Code> transform(const std::vector<std::string>& labels) const;

    /// @brief Encodes a label without extending the dictionary.
    /// @param label Query label.
    /// @return Fitted code, or classes().size() for an unknown label.
    Code encode_query(const std::string& label) const;

    /// @param code Fitted label code.
    /// @return Borrowed label corresponding to the code.
    /// @throws std::out_of_range If the code is outside the fitted dictionary.
    const std::string& decode(Code code) const;

    /// @return Borrowed labels indexed by their fitted codes.
    const std::vector<std::string>& classes() const noexcept {
        return classes_;
    }

private:
    std::vector<std::string> classes_;
    std::unordered_map<std::string, Code> codes_;
};

/// @brief Carries a fitted set code or query member codes.
struct EncodedSetQuery {
    Code code;                  ///< Whole-set code, or the number of fitted sets for a novel set.
    std::vector<Code> members;  ///< Sorted member codes; novel member codes are query-local.
};

/// Fitted whole sets and member labels; distinct sets have distinct stored codes.
class SetEncoder {
public:
    /// @brief Fits deterministic codes from the training sets.
    /// @param sets Training sets in any member order.
    /// @return An encoder with distinct codes for whole sets and a separate member dictionary.
    /// @throws std::length_error If distinct sets or members exceed the code range.
    static SetEncoder fit(std::vector<std::vector<std::string>> sets);

    /// @brief Gets a stored set code.
    /// @param labels Members of a known set, in any order.
    /// @return Its fitted whole-set code.
    /// @throws std::invalid_argument If the set was absent during fitting.
    Code encode(std::vector<std::string> labels) const;

    /// @param sets Fitted sets to encode.
    /// @return Whole-set codes in input order.
    /// @throws std::invalid_argument If a set was absent during fitting.
    std::vector<Code> transform(const std::vector<std::vector<std::string>>& sets) const;

    /// @brief Encodes a set without extending the stored dictionaries.
    /// @param labels Query members; duplicates are removed.
    /// @return Whole-set code and sorted member codes, including query-local codes for unknown
    /// members.
    /// @throws std::length_error If query-local member codes exceed the code range.
    EncodedSetQuery encode_query(std::vector<std::string> labels) const;

    /// @param code Fitted whole-set code.
    /// @return Borrowed canonical member labels for the set.
    /// @throws std::out_of_range If the code is outside the fitted dictionary.
    const std::vector<std::string>& decode(Code code) const;

    /// @return Borrowed canonical sets indexed by whole-set code.
    const std::vector<std::vector<std::string>>& classes() const noexcept {
        return classes_;
    }

    /// @return Borrowed labels indexed by member code.
    const std::vector<std::string>& member_classes() const noexcept {
        return members_.classes();
    }

    /// @return Borrowed member-code sets indexed by whole-set code.
    const std::vector<std::vector<Code>>& dictionary() const noexcept {
        return dictionary_;
    }

private:
    std::vector<std::vector<std::string>> classes_;
    std::unordered_map<std::string, Code> codes_;

    LabelEncoder members_;
    std::vector<std::vector<Code>> dictionary_;
};

}  // namespace mixdex
