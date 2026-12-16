/// @file exceptions.hpp
/// @brief Attaches the throw site to Mixdex diagnostics.

#pragma once
#include <cstdint>
#include <source_location>
#include <string>
#include <string_view>

namespace mixdex::detail {

/// @brief Captures the file and line at compile time for runtime diagnostics.
struct ErrorSite {
    std::string_view file;     ///< Base name without the build path.
    std::uint_least32_t line;  ///< One-based source line.

    /// @param location Source position of the failed check.
    consteval explicit ErrorSite(std::source_location location) :
        file(location.file_name()), line(location.line()) {
        file.remove_prefix(file.find_last_of("/\\") + 1);
    }
};

/// @param message Diagnostic without the source location.
/// @param location Call site of the failed check.
/// @throws Exception With the source file name and line number.
template <class Exception>
[[noreturn]] void fail(std::string_view message,
                       ErrorSite location = ErrorSite(std::source_location::current())) {
    std::string diagnostic(message);
    diagnostic.append(" [")
        .append(location.file)
        .append(":")
        .append(std::to_string(location.line))
        .append("]");
    throw Exception(diagnostic);
}

}  // namespace mixdex::detail
