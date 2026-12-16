/// @file test_encoding.cpp

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "mixdex/distance.hpp"
#include "mixdex/encoding.hpp"
#include "mixdex/types.hpp"
#include "test_check.hpp"

namespace {
using namespace mixdex;
using mixdex::test::check_throws;

void check_scalar_labels() {
    auto encoder = LabelEncoder::fit({"b", "a", "b", ""});
    MIXDEX_CHECK(encoder.classes() == std::vector<std::string>({"", "a", "b"}));
    MIXDEX_CHECK(encoder.transform({"b", "", "a"}) == std::vector<Code>({2, 0, 1}));
    MIXDEX_CHECK(encoder.decode(1) == "a");
    MIXDEX_CHECK(encoder.encode_query("new") == 3);
    check_throws<std::invalid_argument>([&] {
        encoder.encode("new");
    });
    check_throws<std::out_of_range>([&] {
        encoder.decode(-1);
    });
    check_throws<std::out_of_range>([&] {
        encoder.decode(3);
    });
    MIXDEX_CHECK(encoder.classes().size() == 3);
    auto unicode = LabelEncoder::fit({"\xf0\x9f\x98\x80", "\xce\xb1", "a", "\xc3\xa9"});
    MIXDEX_CHECK(unicode.classes() ==
                 std::vector<std::string>({"a", "\xc3\xa9", "\xce\xb1", "\xf0\x9f\x98\x80"}));
    auto empty = LabelEncoder::fit({});
    MIXDEX_CHECK(empty.classes().empty() && empty.encode_query("x") == 0);
    check_throws<std::invalid_argument>([&] {
        empty.encode("x");
    });
}

void check_set_labels() {
    auto encoder = SetEncoder::fit({{"b", "a", "a"}, {}, {"a"}, {"b", "a"}});
    MIXDEX_CHECK(encoder.classes() ==
                 std::vector<std::vector<std::string>>({{}, {"a"}, {"a", "b"}}));
    MIXDEX_CHECK(encoder.member_classes() == std::vector<std::string>({"a", "b"}));
    MIXDEX_CHECK(encoder.dictionary() == std::vector<std::vector<Code>>({{}, {0}, {0, 1}}));
    MIXDEX_CHECK(encoder.encode({"b", "a", "b"}) == 2);
    MIXDEX_CHECK(encoder.decode(2) == std::vector<std::string>({"a", "b"}));
    check_throws<std::invalid_argument>([&] {
        encoder.encode({"a", "new"});
    });
    auto query = encoder.encode_query({"z", "a", "new", "z"});
    MIXDEX_CHECK(query.code == 3 && query.members == std::vector<Code>({0, 2, 3}));
    MIXDEX_CHECK(encoder.encode_query({}).code == 0);
    MIXDEX_CHECK(encoder.encode_query({"b", "a"}).code == 2);
    MIXDEX_CHECK(encoder.classes().size() == 3 && encoder.member_classes().size() == 2);

    Dataset data({}, {0, 1, 2}, 3, 0, 1, {FeatureType::Categorical}, {}, {"set"});
    data.set_category_sets(0, encoder.dictionary());
    auto partial = encoder.encode_query({"a", "z"});
    MIXDEX_CHECK(data.categorical_distance(0, partial.members, 1) == 0.5);
    MIXDEX_CHECK(data.categorical_distance(0, partial.members, 2) == 2.0 / 3.0);
    MIXDEX_CHECK(distance(data, 1, 2) == 0.5);

    std::vector<std::vector<std::string>> values{
        {"ab", "c"}, {"a", "bc"}, {""}, {}, {"1:a"}, {"1", "a"}, {std::string("a\0b", 3)}
    };
    auto delimiters = SetEncoder::fit(values);
    MIXDEX_CHECK(delimiters.classes().size() == values.size());
    for (const auto& value : values)
    {
        MIXDEX_CHECK(delimiters.decode(delimiters.encode(value)) ==
                     canonicalize_category_set(value));
    }
    auto empty = SetEncoder::fit({});
    MIXDEX_CHECK(empty.encode_query({}).code == 0 && empty.encode_query({}).members.empty());
    check_throws<std::out_of_range>([&] {
        encoder.decode(3);
    });
}
}  // namespace

int main() {
    check_scalar_labels();
    check_set_labels();
    return 0;
}
