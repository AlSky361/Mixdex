/// @file test_check.hpp
/// @brief Checks test outcomes and reports failures at the call site.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <source_location>
#include <string_view>
#include <utility>

namespace mixdex::test {

/// @param actual,expected Values to compare. Only identical infinities match.
/// @param absolute Nonnegative tolerance in the units of the values.
/// @param relative Nonnegative tolerance relative to the larger magnitude.
/// @return Whether either tolerance is met. NaNs always fail.
inline bool close(double actual, double expected, double absolute, double relative = 0.0) {
    if (!std::isfinite(actual) || !std::isfinite(expected))
    {
        return actual == expected;
    }
    const double scale = std::max(std::abs(actual), std::abs(expected));
    return std::abs(actual - expected) <= std::max(absolute, relative * scale);
}

/// @param failed Whether the condition was false.
/// @param expression Text of the checked expression.
/// @param location Location of the failed check.
inline void check_failure(bool failed,
                          const char* expression,
                          std::source_location location = std::source_location::current()) {
    if (failed)
    {
        std::fprintf(stderr,
                     "FAILED %s:%llu: %s\n",
                     location.file_name(),
                     static_cast<unsigned long long>(location.line()),
                     expression);
        std::exit(1);
    }
}

/// @param action Operation expected to throw Exception.
/// @param matches Checks the message of the caught exception.
/// @param location Location of the check.
template <class Exception, class Action, class Match>
void check_throws_matching(Action&& action,
                           Match&& matches,
                           std::source_location location = std::source_location::current()) {
    try
    { std::forward<Action>(action)(); } catch (const Exception& error)
    {
        check_failure(!std::forward<Match>(matches)(std::string_view(error.what())),
                      "exception message did not match",
                      location);
        return;
    } catch (...)
    { check_failure(true, "unexpected exception type", location); }
    check_failure(true, "expected exception was not thrown", location);
}

/// @param action Operation expected to throw Exception.
/// @param message Optional exact diagnostic before the source suffix.
/// @param location Location of the check.
template <class Exception, class Action>
void check_throws(Action&& action,
                  std::string_view message = {},
                  std::source_location location = std::source_location::current()) {
    check_throws_matching<Exception>(
        std::forward<Action>(action),
        [message](std::string_view actual) {
            if (message.empty() || actual == message)
            {
                return true;
            }
            const auto suffix = actual.substr(std::min(message.size(), actual.size()));
            const auto colon = suffix.rfind(':');
            return actual.starts_with(message) && suffix.starts_with(" [") &&
                   suffix.ends_with(']') && colon != std::string_view::npos && colon > 2 &&
                   colon + 2 < suffix.size() &&
                   suffix.find_first_of("/\\") == std::string_view::npos &&
                   suffix.find_first_not_of("0123456789", colon + 1) == suffix.size() - 1;
        },
        location);
}

/// @param action Operation expected to throw Exception.
/// @param fragment Required substring of the exception message.
/// @param location Location of the check.
template <class Exception, class Action>
void check_throws_containing(Action&& action,
                             std::string_view fragment,
                             std::source_location location = std::source_location::current()) {
    check_throws_matching<Exception>(
        std::forward<Action>(action),
        [fragment](std::string_view actual) {
            return actual.find(fragment) != std::string_view::npos;
        },
        location);
}

}  // namespace mixdex::test

/// @def MIXDEX_CHECK(...)
/// Checks a condition and reports its text on failure.
#define MIXDEX_CHECK(...) ::mixdex::test::check_failure(!(__VA_ARGS__), #__VA_ARGS__)
