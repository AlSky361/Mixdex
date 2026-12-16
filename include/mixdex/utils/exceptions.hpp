/// @file exceptions.hpp
/// @brief Attaches the throw site to Mixdex diagnostics.

#pragma once
#include <source_location>
#include <string>
#include <string_view>

namespace mixdex::detail {

/// @param message Diagnostic without the source location.
/// @param location Call site of the failed check.
/// @throws Exception With the source file name and line number.
template <class Exception>
[[noreturn]] void fail(std::string_view message,
                       std::source_location location = std::source_location::current()) {
    std::string_view file = location.file_name();
    file.remove_prefix(file.find_last_of("/\\") + 1);
    std::string diagnostic(message);
    diagnostic.append(" [")
        .append(file)
        .append(":")
        .append(std::to_string(location.line()))
        .append("]");
    throw Exception(diagnostic);
}

}  // namespace mixdex::detail
